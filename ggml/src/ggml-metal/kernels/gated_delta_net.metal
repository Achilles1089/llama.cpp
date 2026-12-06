#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    if (K == 1) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// THE QWEN4 GDN DECODE STEP (Forge, 2026-12-05, GDN_STEP_SPEC §4.5): one token per sequence, everything between the
// in-projections and the out-projection in one dispatch — the 4-tap conv + SiLU, the q/k L2 norms, sigmoid(beta),
// softplus(alpha + dt)*a, the delta rule and (K1, R == 1) the gated norm. Each stage is the TEXT of the kernel it replaces
// (ssm.metal kernel_ssm_conv_f32_f32_4, norm.metal kernel_rms_norm_fuse_impl, unary.metal, binbcast.metal, the
// recurrence above), with the same lane map, and every old kernel boundary is a fence (threadgroup memory + a barrier),
// so nothing contracts across it: the outputs are meant to be bit-identical to today's chain.
//   grid (H_v, n_seqs, R) x (32, NSG): threadgroup (h, s, r) owns rows [r*SV/R, (r+1)*SV/R) of head h's state, one
//   simdgroup per SV/R/NSG rows; simdgroups 0/1/2 make q(kh)/k(kh)/v(h) (lane l owns elements 4l..4l+3), simdgroup 3
//   beta and g. R > 1 (K2): the threadgroups of a head each redo the prework, o is written raw and the host's second
//   dispatch (kernel_rms_norm_mul_gate_f32_4, in place) does the gated norm.
// In place (the state source is the cache rows): each thread reads its state floats first and writes the same addresses
// last, and threadgroups own disjoint (s, h, rows) blocks. The conv rows are never written here (heads h and h + H_k both
// read the q/k channels of kh): the new history goes to dst's tail segment.

constant short FC_qwen4_gdn_step_sv  [[function_constant(FC_QWEN4_GDN_STEP + 0)]]; // S_v = 128 (short, as FC_gated_delta_net_ne20)
constant int   FC_qwen4_gdn_step_nc  [[function_constant(FC_QWEN4_GDN_STEP + 1)]]; // 4 (int, as FC_ssm_conv_nc)
constant bool  FC_qwen4_gdn_step_dbg [[function_constant(FC_QWEN4_GDN_STEP + 2)]]; // write the scratch segment

template<short NSG, short R>
kernel void kernel_qwen4_gdn_step_impl(
        constant ggml_metal_kargs_qwen4_gdn_step & args,
        device const char * qkv,
        device const char * zz,
        device const char * bb,
        device const char * aa,
        device const char * cw,
        device const char * dtp,
        device const char * sap,
        device const char * nwp,
        device const char * cs,
        device const char * ss,
        device       char * dst,                 // [o | tail | state | scratch]
        device       char * sout,                // new state rows: the cache view when fused, else dst's state segment
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define S_v FC_qwen4_gdn_step_sv
    constexpr short SV  = 128;          // array sizing only; supports_op guarantees S_v == 128
    constexpr short RPT = SV/R;         // rows per threadgroup
    constexpr short RPS = RPT/NSG;      // rows per simdgroup (2..16)

    const int   h  = tgpig.x;           // value head
    const int   s  = tgpig.y;           // sequence
    const int   r  = tgpig.z;           // row block, 0 when R == 1
    const int   kh = h % args.h_k;      // tiled head order (the recurrence above: i01 = i21 % ne01)
    const short tx = tiisg;

    threadgroup float4 * tq4 = (threadgroup float4 *) (shmem + 0*SV);     // q̂
    threadgroup float4 * tk4 = (threadgroup float4 *) (shmem + 1*SV);     // k̂
    threadgroup float  * tv  = shmem + 2*SV;                               // v
    threadgroup float  * ty  = shmem + 3*SV;                               // y*scale (R == 1)
    threadgroup float  * tsc = shmem + 4*SV;                               // [0] beta, [1] g
    threadgroup float4 * tf4 = (threadgroup float4 *) (shmem + 4*SV + 4);  // [0], [1] fence slots of the g chain

    // debug scratch: [q̂ H_k*SV | k̂ H_k*SV | v H_v*SV | beta H_v | g H_v | y H_v*SV]
    device float * scr = (device float *) (dst + args.off_scr + s*args.nb_scr);

    // P0: this thread's state first (the recurrence above: 4 floats of a row per lane, RPS rows)
    const int row0 = r*RPT + sgitg*RPS;
    device const float * s_head = (device const float *) (ss + s*args.nb_ss) + h*SV*SV;
    float ls[RPS][4];
    FOR_UNROLL (short k = 0; k < RPS; ++k) {
        device const float * s_ptr = s_head + (row0 + k)*SV;
        FOR_UNROLL (short j = 0; j < 4; j++) {
            const short is = tx*4 + j;
            ls[k][j] = s_ptr[is];
        }
    }

    // P1: the prework
    if (sgitg < 3) {                     // uniform per simdgroup
        const int base = sgitg == 0 ? kh*SV : sgitg == 1 ? args.h_k*SV + kh*SV : 2*args.h_k*SV + h*SV;
        const int c0   = base + 4*tx;    // this lane's 4 channels = elements 4tx..4tx+3 of the head
        device const float  * P  = (device const float *) (qkv + s*args.nb_qkv) + c0;
        device const float4 * e4 = (device const float4 *) ((device const float *) (cs + s*args.nb_cs) + 3*c0);
        device const float4 * w4 = (device const float4 *) ((device const float *) cw + 4*c0);
        const float4 ea = e4[0], eb = e4[1], ec = e4[2];
        const float e[12] = { ea[0], ea[1], ea[2], ea[3], eb[0], eb[1], eb[2], eb[3], ec[0], ec[1], ec[2], ec[3] };
        const float Pj[4] = { P[0], P[1], P[2], P[3] };
        float u[4];
        FOR_UNROLL (short j = 0; j < 4; ++j) {          // ssm.metal kernel_ssm_conv_f32_f32_4, silu folded true
            const int64_t nc = FC_qwen4_gdn_step_nc;
            const float4 s4 = float4(e[3*j + 0], e[3*j + 1], e[3*j + 2], Pj[j]);   // the 4 floats CONCAT writes
            const float4 c4 = w4[j];
            float sumf = 0.0f;
            FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
                sumf += dot(s4, c4);
            }
            u[j] = sumf/(1.0f + exp(-sumf));
        }
        if (r == 0 && (sgitg == 2 || h < args.h_k)) {   // the conv tail, each channel exactly once (the old CONT + CPY)
            device float4 * t4 = (device float4 *) ((device float *) (dst + args.off_tail + s*args.nb_tail) + 3*c0);
            t4[0] = float4(e[1],  e[2],  Pj[0], e[4]);
            t4[1] = float4(e[5],  Pj[1], e[7],  e[8]);
            t4[2] = float4(Pj[2], e[10], e[11], Pj[3]);
        }
        if (sgitg == 2) {
            ((threadgroup float4 *) tv)[tx] = float4(u[0], u[1], u[2], u[3]);
            if (FC_qwen4_gdn_step_dbg && r == 0) {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    scr[2*args.h_k*SV + h*SV + 4*tx + j] = u[j];
                }
            }
        } else {
            threadgroup float4 * x = sgitg == 0 ? tq4 : tk4;
            x[tx] = float4(u[0], u[1], u[2], u[3]);
            simdgroup_barrier(mem_flags::mem_threadgroup);              // fence: the old SSM_CONV -> RMS_NORM boundary
            // norm.metal kernel_rms_norm_fuse_impl<float4, 2> with FC_norm_use_scale (RMS_NORM + SCALE), lane = tpitg.x
            float sumf = 0.0f;
            for (int i00 = tx; i00 < args.ne00_t; i00 += 32) {
                sumf += dot(x[i00], x[i00]);
            }
            sumf = simd_sum(sumf);
            // the kernel's shmem round trip + 2nd simd_sum over [S, 0 x31] is dropped: S + (+0) == S for S >= +0
            const float mean  = sumf/args.ne00;
            const float scale = 1.0f/sqrt(mean + args.eps_l2);
            for (int i00 = tx; i00 < args.ne00_t; i00 += 32) {
                x[i00] = (x[i00]*scale) * args.scale_l2;
            }
            if (FC_qwen4_gdn_step_dbg && r == 0 && h < args.h_k) {
                const float4 xv = x[tx];
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    scr[sgitg*args.h_k*SV + kh*SV + 4*tx + j] = xv[j];
                }
            }
        }
    } else if (sgitg == 3) {             // the whole simdgroup reaches both simdgroup barriers
        if (tx == 0) {                   // beta: unary.metal OP_UNARY_NUM_SIGMOID, TC = float
            const float x = ((device const float *) (bb + s*args.nb_b))[h];
            tsc[0] = (float) (1 / (1 + exp(-x)));
        }
        const int m = h/4;               // g on the float4 group holding h, as the chain's _4 kernels group it
        if (tx == 0) {                   // alpha + dt: binbcast.metal op 0, float4
            tf4[0] = ((device const float4 *) (aa + s*args.nb_a))[m] + ((device const float4 *) dtp)[m];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tx == 0) {                   // softplus: unary.metal OP_UNARY_NUM_SOFTPLUS, float4
            const float4 x = tf4[0];
            tf4[1] = select(log(1 + exp(x)), x, x > 20);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tx == 0) {                   // * a: binbcast.metal op 2 (one IEEE multiply per component)
            tsc[1] = tf4[1][h % 4] * ((device const float *) sap)[h];
            if (FC_qwen4_gdn_step_dbg && r == 0) {
                scr[2*args.h_k*SV + args.h_v*SV + h]             = tsc[0];
                scr[2*args.h_k*SV + args.h_v*SV + args.h_v + h]  = tsc[1];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);                     // B1

    // P2: the recurrence = the kernel above per row (G == 1, K == 1, one token)
    {
        const float scale = 1.0f / sqrt((float)S_v);
        threadgroup const float * k_ptr = (threadgroup const float *) tk4;
        threadgroup const float * q_ptr = (threadgroup const float *) tq4;
        const float b     = tsc[0];
        const float g_exp = exp(tsc[1]);
        device float * so = (device float *) (sout + s*args.nb_so) + h*SV*SV;
        FOR_UNROLL (short k = 0; k < RPS; ++k) {
            const int i20 = row0 + k;
            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const short is = tx*4 + j;
                ls[k][j] *= g_exp;
                s_k += ls[k][j]*k_ptr[is];
            }
            s_k = simd_sum(s_k);
            const float d = (tv[i20] - s_k)*b;
            float y = 0.0f;
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const short is = tx*4 + j;
                ls[k][j] += k_ptr[is]*d;
                y += ls[k][j]*q_ptr[is];
            }
            y = simd_sum(y);
            if (tx == 0) {
                if (R == 1) {
                    ty[i20] = y*scale;
                } else {
                    ((device float *) dst)[(s*args.h_v + h)*SV + i20] = y*scale;   // K2: raw o, normed by the 2nd dispatch
                }
                if (FC_qwen4_gdn_step_dbg) {
                    scr[2*args.h_k*SV + args.h_v*SV + 2*args.h_v + h*SV + i20] = y*scale;
                }
            }
            FOR_UNROLL (short j = 0; j < 4; j++) {
                const short is = tx*4 + j;
                so[i20*SV + is] = ls[k][j];
            }
        }
    }

    // P3 (K1): the gated norm = norm.metal kernel_rms_norm_fuse_impl<float4, 4> (NORM_MUL_GATE)
    if (R == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);                 // B2
        if (sgitg == 0) {
            threadgroup const float4 * x  = (threadgroup const float4 *) ty;
            device const float4      * f0 = (device const float4 *) nwp;
            device const float4      * f1 = (device const float4 *) ((device const float *) (zz + s*args.nb_z) + h*SV);
            device       float4      * y  = (device float4 *) ((device float *) dst + (s*args.h_v + h)*SV);
            float sumf = 0.0f;
            for (int i00 = tx; i00 < args.ne00_t; i00 += 32) {
                sumf += dot(x[i00], x[i00]);
            }
            sumf = simd_sum(sumf);
            const float mean  = sumf/args.ne00;
            const float scale = 1.0f/sqrt(mean + args.eps);
            for (int i00 = tx; i00 < args.ne00_t; i00 += 32) {
                const float4 a = (x[i00]*scale)*f0[i00];
                const float4 g = (1 / (1 + exp(-f1[i00])));
                y[i00] = a*g;
            }
        }
    }
#undef S_v
}

typedef decltype(kernel_qwen4_gdn_step_impl<32, 1>) kernel_qwen4_gdn_step_t;

template [[host_name("kernel_qwen4_gdn_step_f32_nsg32_r1")]] kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<32, 1>;
template [[host_name("kernel_qwen4_gdn_step_f32_nsg16_r1")]] kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<16, 1>;
template [[host_name("kernel_qwen4_gdn_step_f32_nsg8_r1")]]  kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<8,  1>;
template [[host_name("kernel_qwen4_gdn_step_f32_nsg16_r2")]] kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<16, 2>;
template [[host_name("kernel_qwen4_gdn_step_f32_nsg8_r2")]]  kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<8,  2>;
template [[host_name("kernel_qwen4_gdn_step_f32_nsg8_r4")]]  kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<8,  4>;
template [[host_name("kernel_qwen4_gdn_step_f32_nsg16_r4")]] kernel kernel_qwen4_gdn_step_t kernel_qwen4_gdn_step_impl<16, 4>;
