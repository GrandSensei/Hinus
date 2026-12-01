#include <assert.h>
#include <stdio.h>

#include "src/test_ops.h"
#include "src/test_tensor.h"


int main(void) {
    tensor_test();
    ops_test();

    printf("All tests passed!\n");

}
