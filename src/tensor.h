//
// Created by Mustafa on 21/09/2026.
//

#ifndef TENSOR_H
#define TENSOR_H


#define TENSOR_MAX_DIMS 4
// Tensor describes memory but does not own it.
typedef struct {

        //points towards the contiguous block of data.
        float *data;

        //the number of axes that are meaningful.
        int ndim;

        // shape[k] is the size of axis k
        int shape[4];

        // strides[k] is the number of floats to skip in memory to move one step along axis k.
        int strides[4];



    }Tensor;

Tensor tensor_make(float *data, int ndim, const int *shape); // This is the constructor of the Tensor


long   tensor_numel(const Tensor *t); //gives number of elements
void   tensor_contiguous_strides(Tensor *t); //writes down the strides based on the shape of the tensor
float *tensor_at(const Tensor *t, const int *idx); // returns a particular element, also used to edit a value of the element
Tensor tensor_transpose(Tensor t, int a, int b); // switches the row a and row b.
void   tensor_print(const Tensor *t, const char *name); // prints out the tensor and gives it a name in the printout as well for debugging.
int tensor_is_contiguous(const Tensor *t); // checks if the tensor is contigous
Tensor tensor_reshape(Tensor t, int ndim, const int *shape); // This reshapes the entire Tensor
int tensor_next_index(const Tensor *t, int *idx);
int tensor_is_same_shape(const Tensor *a, const Tensor *b);
int tensor_ok_if_same_buffer(const Tensor *a, const Tensor *b);
Tensor tensor_broadcast(Tensor t, int ndim, const int *shape);
int tensor_is_writable(const Tensor *t); // checks if the tensor is writable
#endif //TENSOR_H
