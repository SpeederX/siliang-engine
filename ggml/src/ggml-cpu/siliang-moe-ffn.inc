// Single-token CPU MoE FFN. This file is included in ggml-cpu.c to share the
// quant dispatch, threadpool, and weight provider used by MUL_MAT_ID.
enum { SILIANG_FFN_ROWS = 64 };

struct siliang_ffn_team {
    atomic_int next_gate_tile;
    int active_slots;
};

struct GGML_CACHE_ALIGN siliang_ffn_slot {
    atomic_int remaining_gate_tiles;
    atomic_int next_down_tile;
    int output_slot;
    const char * weight[3];
};

static size_t siliang_ffn_hidden_stride(const struct ggml_tensor * dst) {
    return GGML_PAD(ggml_row_size(GGML_TYPE_Q8_0, dst->src[0]->ne[1]), GGML_CACHE_LINE);
}

static size_t siliang_ffn_work_size(const struct ggml_tensor * dst) {
    const struct ggml_tensor * gate = dst->src[0];
    const size_t n_slots = dst->src[4]->ne[0];
    const size_t hidden = siliang_ffn_hidden_stride(dst);
    const size_t fixed = GGML_CACHE_LINE - 1 + GGML_PAD(sizeof(struct siliang_ffn_team), GGML_CACHE_LINE) +
            GGML_PAD(sizeof(int64_t)*(size_t) gate->ne[2], GGML_CACHE_LINE) +
            GGML_PAD(ggml_row_size(GGML_TYPE_Q8_K, gate->ne[0]), GGML_CACHE_LINE);
    GGML_ASSERT(n_slots <= (SIZE_MAX - fixed)/(sizeof(struct siliang_ffn_slot) + hidden));
    return fixed + n_slots*(sizeof(struct siliang_ffn_slot) + hidden);
}

static void siliang_ffn_prepare_slots(const struct ggml_compute_params * params, struct ggml_tensor * dst,
        struct siliang_ffn_team * team, struct siliang_ffn_slot * slots, int64_t * counts,
        int n_gate_tiles) {
    const struct ggml_tensor * ids = dst->src[4];
    const int n_experts = (int) dst->src[0]->ne[2];
    memset(counts, 0, n_experts*sizeof(*counts));
    team->active_slots = 0;
    atomic_store_explicit(&team->next_gate_tile, 0, memory_order_relaxed);
    for (int i = 0; i < ids->ne[0]; ++i) {
        const int expert = ((const int32_t *) ids->data)[i];
        if (expert < 0) {
            memset((char *) dst->data + i*dst->nb[1], 0, (size_t) dst->ne[0]*sizeof(float));
            continue;
        }
        GGML_ASSERT(expert < n_experts);
        ++counts[expert];
        struct siliang_ffn_slot * slot = &slots[team->active_slots++];
        slot->output_slot = i;
        atomic_store_explicit(&slot->remaining_gate_tiles, n_gate_tiles, memory_order_relaxed);
        atomic_store_explicit(&slot->next_down_tile, 0, memory_order_relaxed);
    }

#if defined(_WIN32)
    struct ggml_siliangem_cache_state * state = params->siliangem_cache;
    if (state) {
        siliangem_bind_state(state);
        for (int role = 0; role < 3; ++role) {
            const struct ggml_tensor * w = dst->src[role];
            siliangem_observe_layer(w->name, counts, n_experts, 1);
            state->reordered = siliangem_prepare_async(w->name, counts, n_experts, state->order,
                    &state->n_hits, &state->n_active);
            if (state->reordered) {
                if (state->n_hits < state->n_active) {
                    siliangem_wait();
                }
            } else if (!siliangem_prepare(w->name, counts, n_experts)) {
                ggml_moe_prefetch_experts(state, w, counts, n_experts, w->nb[2]);
            }
        }
    }
#else
    GGML_UNUSED(params);
#endif
    // Preparing another projection can service I/O, reset transient storage,
    // or evict an entry. Resolve all pointers after all provider mutations.
    // The provider then stays read-only through the graph's node boundary.
    for (int role = 0; role < 3; ++role) {
        const struct ggml_tensor * w = dst->src[role];
#if defined(_WIN32)
        const bool managed = w->buffer && ggml_backend_buffer_is_siliang_managed(w->buffer);
#endif
        for (int j = 0; j < team->active_slots; ++j) {
            struct siliang_ffn_slot * slot = &slots[j];
            const int expert = ((const int32_t *) ids->data)[slot->output_slot];
            const char * cached = NULL;
#if defined(_WIN32)
            if (state) {
                cached = siliangem_ptr(w->name, expert, w->nb[2], 0, managed);
                if (!cached && g_siliangem.ready) {
                    ++g_siliangem.ptr_declines;
                }
            }
            GGML_ASSERT(cached || !managed);
#endif
            slot->weight[role] = cached ? cached : (const char *) w->data + (size_t) expert*w->nb[2];
        }
    }
#if defined(_WIN32)
    if (state) {
        for (int j = 0; j < team->active_slots; ++j) {
            const int expert = ((const int32_t *) ids->data)[slots[j].output_slot];
            if (counts[expert] > 0) {
                for (int role = 0; role < 3; ++role) {
                    siliangem_note_cne1(counts[expert]);
                }
                counts[expert] = 0;
            }
        }
    }
#endif
}

static void siliang_ffn_gate_tile(const struct ggml_tensor * dst, struct siliang_ffn_slot * slot,
        const char * input_q8k, char * hidden_q8, int tile) {
    const struct ggml_tensor * gate = dst->src[0];
    const struct ggml_tensor * up = dst->src[1];
    const int first = tile*SILIANG_FFN_ROWS;
    const int n = MIN(gate->ne[1] - first, SILIANG_FFN_ROWS);
    ggml_vec_dot_t dot = type_traits_cpu[gate->type].vec_dot;
    float g[SILIANG_FFN_ROWS], u[SILIANG_FFN_ROWS];
    for (int i = 0; i < n; ++i) {
        const size_t row = (size_t) first + i;
        dot((int) gate->ne[0], &g[i], 0, slot->weight[0] + row*gate->nb[1], 0, input_q8k, 0, 1);
        dot((int) up->ne[0], &u[i], 0, slot->weight[1] + row*up->nb[1], 0, input_q8k, 0, 1);
    }
    ggml_vec_swiglu_f32(n, g, g, u);
    type_traits_cpu[GGML_TYPE_Q8_0].from_float(g, hidden_q8 + ggml_row_size(GGML_TYPE_Q8_0, first), n);
    // The last decrement publishes every quantized hidden block for this expert.
    atomic_fetch_add_explicit(&slot->remaining_gate_tiles, -1, memory_order_acq_rel);
}

static void siliang_ffn_down_tile(struct ggml_tensor * dst, const struct siliang_ffn_slot * slot,
        const char * hidden_q8, int tile) {
    const struct ggml_tensor * down = dst->src[2];
    const int first = tile*SILIANG_FFN_ROWS;
    const int end = first + (int) MIN(down->ne[1] - first, SILIANG_FFN_ROWS);
    float * out = (float *) ((char *) dst->data + (size_t) slot->output_slot*dst->nb[1]);
    ggml_vec_dot_t dot = type_traits_cpu[down->type].vec_dot;
    for (int i = first; i < end; ++i) {
        dot((int) down->ne[0], out+i, 0, slot->weight[2] + (size_t) i*down->nb[1], 0, hidden_q8, 0, 1);
    }
}

static void ggml_compute_forward_siliang_moe_ffn(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * gate = dst->src[0];
    const struct ggml_tensor * down = dst->src[2];
    const struct ggml_tensor * x = dst->src[3];
    const int n_slots = (int) dst->src[4]->ne[0];
    GGML_ASSERT(ggml_siliang_moe_ffn_supported(gate, dst->src[1], down, x, dst->src[4], true));
    GGML_ASSERT(params->wsize >= siliang_ffn_work_size(dst));
    const size_t hidden_stride = siliang_ffn_hidden_stride(dst);
    const int gate_tiles = (int) ((gate->ne[1] + SILIANG_FFN_ROWS - 1)/SILIANG_FFN_ROWS);
    const int down_tiles = (int) ((down->ne[1] + SILIANG_FFN_ROWS - 1)/SILIANG_FFN_ROWS);
    GGML_ASSERT((int64_t) n_slots*gate_tiles + params->nth < INT_MAX);
    GGML_ASSERT((int64_t) down_tiles + params->nth < INT_MAX);

    char * cursor = (char *) GGML_PAD((uintptr_t) params->wdata, GGML_CACHE_LINE);
    struct siliang_ffn_team * team = (struct siliang_ffn_team *) cursor;
    cursor += GGML_PAD(sizeof(*team), GGML_CACHE_LINE);
    struct siliang_ffn_slot * slots = (struct siliang_ffn_slot *) cursor;
    cursor += (size_t) n_slots*sizeof(*slots);
    int64_t * counts = (int64_t *) cursor;
    cursor += GGML_PAD((size_t) gate->ne[2]*sizeof(*counts), GGML_CACHE_LINE);
    char * input_q8k = cursor;
    cursor += GGML_PAD(ggml_row_size(GGML_TYPE_Q8_K, gate->ne[0]), GGML_CACHE_LINE);
    char * hidden = cursor;
    if (params->ith == 0) {
        siliang_ffn_prepare_slots(params, dst, team, slots, counts, gate_tiles);
        if (team->active_slots) {
            type_traits_cpu[GGML_TYPE_Q8_K].from_float((const float *) x->data, input_q8k, gate->ne[0]);
        }
    }
    ggml_barrier(params->threadpool);
    const int active = team->active_slots;
    const int total_gate_tiles = active*gate_tiles;
    int preferred = 0;
    for (;;) {
        bool gates_pending = false;
        int scanned = 0;
        for (; scanned < active; ++scanned) {
            const int s = (preferred + scanned) % active;
            struct siliang_ffn_slot * slot = &slots[s];
            if (atomic_load_explicit(&slot->remaining_gate_tiles, memory_order_acquire) != 0) {
                gates_pending = true;
                continue;
            }
            if (atomic_load_explicit(&slot->next_down_tile, memory_order_relaxed) >= down_tiles) {
                continue;
            }
            const int tile = atomic_fetch_add_explicit(&slot->next_down_tile, 1, memory_order_relaxed);
            if (tile < down_tiles) {
                siliang_ffn_down_tile(dst, slot, hidden + (size_t) s*hidden_stride, tile);
                preferred = s;
                break;
            }
        }
        if (scanned < active) {
            continue;
        }
        if (!gates_pending) {
            return;
        }
        if (atomic_load_explicit(&team->next_gate_tile, memory_order_relaxed) < total_gate_tiles) {
            const int tile = atomic_fetch_add_explicit(&team->next_gate_tile, 1, memory_order_relaxed);
            if (tile < total_gate_tiles) {
                const int s = tile / gate_tiles;
                siliang_ffn_gate_tile(dst, &slots[s], input_q8k, hidden + (size_t) s*hidden_stride, tile % gate_tiles);
                preferred = s;
                continue;
            }
        }
        ggml_thread_cpu_relax();
    }
}
