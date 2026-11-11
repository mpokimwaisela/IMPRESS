#ifndef EMVP_DPU_COMMON_H_
#define EMVP_DPU_COMMON_H_

#include <stdint.h>

typedef uint32_t T;

typedef struct {
    uint8_t modulus;      
    uint8_t reserved0;    
    uint16_t barrett_mu;  
} rns_modulus_info_t;

// Constants for dpu_gemv_rns_crt, which reconstructs each output mod p on the
// DPU: placed in MRAM after C, 8-byte aligned. Centered encoding: residue i of
// a sum gets centered_offset[i] (= B mod m_i) added first, and offset_mod_p
// (= B mod p) is subtracted at the end. Mixed-radix digits:
//   v_i = (r_i - sum_{j<i} v_j * garner_w[i][j]) * garner_inv[i]  (mod m_i)
// with garner_w[i][j] = (m_0..m_{j-1}) mod m_i, garner_inv[i] =
// (m_0..m_{i-1})^-1 mod m_i; then x mod p = sum_i v_i * (m_0..m_{i-1} mod p).
#define RNS_CRT_MAX_RESIDUES 16
typedef struct {
    uint32_t p;
    uint32_t offset_mod_p;
    uint32_t nr_residues;
    uint32_t pow32_mod_p;  // 2^32 mod p (fast final reduction when p < 2^24)
    uint8_t modulus[RNS_CRT_MAX_RESIDUES];
    uint8_t centered_offset[RNS_CRT_MAX_RESIDUES];
    uint16_t barrett_mu[RNS_CRT_MAX_RESIDUES];
    uint8_t prefix_bytes[RNS_CRT_MAX_RESIDUES][4];  // (m_0..m_{i-1}) mod p, bytes
    uint8_t garner_w[RNS_CRT_MAX_RESIDUES][RNS_CRT_MAX_RESIDUES];
    uint8_t garner_inv[RNS_CRT_MAX_RESIDUES];
} rns_crt_meta_t;

typedef struct {
    uint32_t n_size;      // Real columns per block (b = m / s)
    uint32_t n_size_pad;  // Padded columns per block in MRAM (>= n_size)
    uint32_t nr_rows;     // Real rows assigned to this DPU
    uint32_t max_rows;    // Padded rows allocated in MRAM for this DPU
    uint32_t nr_blocks;   // Number of blocks (s)
    uint32_t modulus;     // Modulo p (0 means no modulo)
    uint32_t aux_data_0;  // Kernel-specific metadata (RNS: number of residues)
} dpu_arguments_t;

// Transfer size between MRAM and WRAM
#ifdef BL
#define BLOCK_SIZE_LOG2 BL
#define BLOCK_SIZE (1u << BLOCK_SIZE_LOG2)
#else
#define BLOCK_SIZE_LOG2 10
#define BLOCK_SIZE (1u << BLOCK_SIZE_LOG2)
#define BL BLOCK_SIZE_LOG2
#endif

#ifndef NR_TASKLETS
#define NR_TASKLETS 16
#endif

#endif
