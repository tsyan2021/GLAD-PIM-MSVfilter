#include <string.h>
#include <mram.h>
#include <stdint.h>
#include <stdio.h>
#include <defs.h>    // me(), NR_TASKLETS
#include <barrier.h>

#define MAX_CHUNK_CAP       (60 * 1024 * 1024)
#define MAX_SEQ             (10000)
#define N_STATE             (2 * 16)   // 128
#define Q                   (16)       // shift 128 bits => 16 states
#define error_buffer        (7)
#define MAX_tasklet_num     (24)

// MRAM data
__mram_noinit uint8_t  rsc[27][N_STATE];        // emission scores (log, uint8_t)
__mram_noinit uint8_t  hmm_score[MAX_SEQ][8];   // [B->M, base, bias, EC_cost, BM_cost, max, best, reserved]
__mram_noinit uint8_t  seq[MAX_CHUNK_CAP];      // all sequences, each terminated by 255
__mram_noinit int      L[MAX_SEQ];              // length of each sequence
__mram_noinit uint32_t seq_start[MAX_SEQ];      // prefix sum: start index in seq[]
__mram_noinit uint64_t seq_cnt;                 // number of sequences

// Host-visible result in MRAM
__mram_noinit uint16_t xj[MAX_SEQ];

// global WRAM buffer (shared among tasklets)
__dma_aligned uint8_t  emit_cache[28][N_STATE];               // HMM emissions in WRAM

// 每個 tasklet 自己的 DP buffer: previous / current 條件概率
__dma_aligned uint16_t dp_prev[MAX_tasklet_num][N_STATE];
__dma_aligned uint16_t dp_curr[MAX_tasklet_num][N_STATE];

// 每個 tasklet 自己的 score cache: 0..4 來自 hmm_score, 5=max, 6=best
__dma_aligned uint16_t score_cache[MAX_tasklet_num][7];

// ★ 新增：每個 tasklet 負責的序列範圍（[begin, end)）
__dma_aligned uint32_t tasklet_seq_begin[MAX_tasklet_num];
__dma_aligned uint32_t tasklet_seq_end[MAX_tasklet_num];

BARRIER_INIT(dpu_barrier, NR_TASKLETS);

int main(void)
{
    unsigned tid      = me();
    unsigned nthreads = NR_TASKLETS;   // 確保 nthreads <= MAX_tasklet_num

    if (tid == 0) {
        // 1) 把 HMM emission 搬到 WRAM
        for (int row = 0; row < 27; row++) {
            mram_read(&rsc[row], &emit_cache[row], N_STATE);
        }
        // // error_buffer 對應的 symbol 另外塞在 index 27
        // mram_read(&rsc[error_buffer], &emit_cache[27], N_STATE);

        // 2) 計算 seq_start（prefix sum，用來定位 seq[]）
        uint32_t acc_pos = 0;
        for (uint32_t i = 0; i < seq_cnt; i++) {
            seq_start[i] = acc_pos;
            acc_pos += (uint32_t)L[i] + 1;     // +1 跳過 255
        }

        // 3) 計算每個 tasklet 要負責大約多少「長度」（sum of L[i]）
        uint64_t total_len = 0;
        for (uint32_t i = 0; i < seq_cnt; i++) {
            total_len += (uint64_t)L[i];
        }

        if (nthreads > MAX_tasklet_num) {
            // 保險一點，可以印錯誤或直接 clamp
            nthreads = MAX_tasklet_num;
        }

        uint64_t target_len = (total_len + nthreads - 1) / nthreads;   // ceil

        // 4) 走一次 L[i]，用 greedy 把序列切成 nthreads 段
        uint32_t cur_t      = 0;
        uint64_t acc_len    = 0;

        tasklet_seq_begin[0] = 0;

        for (uint32_t i = 0; i < seq_cnt; i++) {

            // 如果不是最後一個 tasklet，而且目前累積長度已經達到目標，
            // 且這一段至少有一條序列，就把 [begin, i) 分給 cur_t。
            if (cur_t < nthreads - 1 &&
                acc_len >= target_len &&
                i > tasklet_seq_begin[cur_t]) {

                tasklet_seq_end[cur_t] = i;
                cur_t++;
                tasklet_seq_begin[cur_t] = i;
                acc_len = 0;
            }

            acc_len += (uint64_t)L[i];
        }

        // 最後一個 tasklet 拿剩下的所有序列
        tasklet_seq_end[cur_t] = (uint32_t)seq_cnt;
        for (uint32_t t = cur_t + 1; t < nthreads; t++) {
            tasklet_seq_begin[t] = tasklet_seq_end[t] = (uint32_t)seq_cnt;   // 沒工作
        }
    }

    barrier_wait(&dpu_barrier);

    // 取得自己要處理的序列範圍
    uint32_t my_begin = tasklet_seq_begin[tid];
    uint32_t my_end   = tasklet_seq_end[tid];

    for (uint32_t seq_idx = my_begin; seq_idx < my_end; ++seq_idx) {

        uint32_t start = seq_start[seq_idx];
        uint32_t len   = (uint32_t)L[seq_idx];

        // dp pointer
        uint16_t *prev = dp_prev[tid];
        uint16_t *curr = dp_curr[tid];

        // init
        memset(prev, 0, N_STATE * sizeof(uint16_t));

        score_cache[tid][0] = hmm_score[seq_idx][0]; // B->M
        score_cache[tid][1] = hmm_score[seq_idx][1]; // base
        score_cache[tid][2] = hmm_score[seq_idx][2]; // bias
        score_cache[tid][3] = hmm_score[seq_idx][3]; // EC_cost
        score_cache[tid][4] = hmm_score[seq_idx][4]; // BM_cost
        score_cache[tid][5] = 0;                     // max
        score_cache[tid][6] = 0;                     // best

        // MSV filter
        for (uint32_t i = 0; i < len; i++) {

            int residue = seq[start + i];
            // if (residue == error_buffer)
            //     residue = 27;

            score_cache[tid][5] = 0;   // max 歸零

            #pragma unroll //unrolling
            
            for (int j = 0; j < N_STATE; j++) {

                uint16_t m;

                if (j == 0) {
                    m = 0;
                } else if (j < Q) {
                    // 1..15 來自舊的 112..126
                    m = prev[(N_STATE - Q) + (j - 1)];
                } else {
                    // 16..127 來自舊的 0..111
                    m = prev[j - Q];
                }

                if (emit_cache[residue][j] == 255) {
                    curr[j] = 0;
                } else {
                    if (m < score_cache[tid][0])
                        m = score_cache[tid][0];

                    m += score_cache[tid][2];                // add bias
                    m -= emit_cache[residue][j];             // sub emit cost

                    curr[j] = m;

                    if (score_cache[tid][5] < m)
                        score_cache[tid][5] = m;             // find max
                }
            }

            // overflow
            if (score_cache[tid][5] >= 255 - score_cache[tid][2]) {
                score_cache[tid][6] = 255;
                break;
            }

            // E-state 更新
            score_cache[tid][5] -= score_cache[tid][3];        // find E->j
            if (score_cache[tid][6] < score_cache[tid][5])
                score_cache[tid][6] = score_cache[tid][5];

            // B-state 更新 (B->M)
            if (score_cache[tid][1] < score_cache[tid][6])
                score_cache[tid][0] = score_cache[tid][6] - score_cache[tid][4];

            // prev / curr 交換
            uint16_t *tmp = prev;
            prev = curr;
            curr = tmp;
        }

        xj[seq_idx] = score_cache[tid][6];
    }

    barrier_wait(&dpu_barrier);

    return 0;
}
// printf("\n");
