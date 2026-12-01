//
// Created by Mustafa on 28/10/2026.
//

#ifndef OPS_H
#define OPS_H
#include "tensor.h"


typedef float (*UnaryFn)(float);
typedef float (*BinaryFn)(float, float);

void tensor_map(Tensor *out, const Tensor *a ,UnaryFn f);

void tensor_zip(Tensor *out, const Tensor *a, const Tensor *b, BinaryFn f);

void tensor_reduce(Tensor *out, const Tensor *a, int axis ,BinaryFn f);

void tensor_matmul_composed(Tensor *out, const Tensor *a, const Tensor *b);

void tensor_matmul_naive(Tensor *out, const Tensor *a, const Tensor *b);

void tensor_matmul_ref(Tensor *out, const Tensor *a, const Tensor *b);


#endif //OPS_H
