#ifndef EMVP_DPU_COMMON_H_
#define EMVP_DPU_COMMON_H_

#include <stdint.h>

typedef uint32_t T;

typedef struct {
    uint8_t modulus;
    uint8_t reserved0;
    uint16_t barrett_mu;
} rns_modulus_info_t;

typedef struct {
    uint32_t n_size;
    uint32_t n_size_pad;
    uint32_t nr_rows;
    uint32_t max_rows;
    uint32_t nr_blocks;
    uint32_t modulus;
    uint32_t aux_data_0;
} dpu_arguments_t;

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
