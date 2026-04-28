#ifndef EMVP_DPU_COMMON_H_
#define EMVP_DPU_COMMON_H_

#include <stdint.h>

typedef uint32_t T;

typedef struct {
    uint8_t modulus;      // Small RNS modulus (< 256)
    uint8_t reserved0;    // Reserved for future use / padding
    uint16_t barrett_mu;  // floor(2^16 / modulus) for 16-bit Barrett reduction
} rns_modulus_info_t;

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
