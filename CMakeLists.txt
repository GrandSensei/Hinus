cmake_minimum_required(VERSION 4.2)
project(Transformer_huh C)

set(CMAKE_C_STANDARD 17)

add_executable(Transformer_huh main.c
        src/tensor.c
        src/tensor.h
        src/test_tensor.c
        src/test_tensor.h
        src/ops.c
        src/ops.h
        src/test_ops.c
        src/test_ops.h
)
