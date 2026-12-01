//
// Created by Mustafa on 21/09/2026.
//

#include "tensor.h"
#include <assert.h>
#include <stdio.h>


// reads the Tensor, no copying or editing, returning the total number of elements of the tensor.
long tensor_numel(const Tensor *t) {
    //multiply the shapes.
    assert(t->ndim>=0 && t->ndim<=TENSOR_MAX_DIMS);
    long n =1;
    for (int k=0; k<t->ndim; k++) {
        // assert is needed here instead of if, as it would simply ignore k=0.
        assert(t->shape[k]>0);
        n *= t->shape[k];
    }
    return n;
}

// writes the necessary strides from the shape we made into the Tensor, no copies are made
void tensor_contiguous_strides(Tensor *t) {
    assert(t->ndim>=0 && t->ndim<=TENSOR_MAX_DIMS);
    int s=1;
    for (int k=t->ndim-1; k>=0; k--) {
        t->strides[k] = s;
        s *= t->shape[k];
    }
}

static void swap_int(int *a, int *b) {
    const int t = *a;
    *a = *b;
    *b = t;
}


Tensor tensor_transpose(Tensor t, int a, int b) {
    assert(t.ndim>=0 && t.ndim<=TENSOR_MAX_DIMS);
    assert(a>=0 && a<t.ndim);
    assert(b>=0 && b<t.ndim);
    swap_int(&t.shape[a], &t.shape[b]);
    swap_int(&t.strides[a], &t.strides[b]);
    return t;
}

// This reads a particular element of the tensor, also used to change the value of the element at idx
float *tensor_at(const Tensor *t, const int *idx) {
    assert(t->ndim >= 0 && t->ndim <= TENSOR_MAX_DIMS);
    long k =0;
    for (int i=0; i<t->ndim; i++) {
        assert(idx[i]>=0 && idx[i]<t->shape[i]);
        k += (long) idx[i]*t->strides[i];
    }
 return t->data+k;  //reads as: See where address of t leads us to, then go to data from there
                    //and add k to it, see where the data offset points to
}


// void tensor_print(const Tensor *t, const char *name) {
//     int off = TENSOR_MAX_DIMS-t->ndim; // if I need padding. basically the axes will be filled from right to left on the Tensor
//     int s[TENSOR_MAX_DIMS]={1,1,1,1};
//     for (int k=0; k<t->ndim; k++) s[k+off]=t->shape[k];
//     printf("%s: ndim=%d%s shape=(", name, t->ndim,
//         tensor_is_contiguous(t) ? "\n" : " [non-contiguous]\n");
//     for (int k = 0; k < t->ndim; k++)
//         printf("%d%s", t->shape[k], k + 1 < t->ndim ? "," : "");
//     printf(")\n");
//     for (int i=0; s[0]>i; i++) {
//         for (int j=0; s[1]>j; j++) {
//             for (int k=0; s[2]>k; k++) {
//                 for (int l=0; s[3]>l; l++) {
//                     int full[TENSOR_MAX_DIMS]={i,j,k,l};
//                     printf("%8.3f", *tensor_at(t, full+off));
//                 }
//                 printf("\n");
//             }
//             printf("\n");
//         }
//     }
// }

/// I think I can use tensor_next_index to work print better
///

void tensor_print(const Tensor *t, const char *name) {
    int idx[TENSOR_MAX_DIMS]={0,0,0,0};
    printf("%s: ndim=%d%s shape=(", name, t->ndim,
    tensor_is_contiguous(t) ? "\n" : " [non-contiguous]\n");
    for (int k = 0; k < t->ndim; k++)
        printf("%d%s", t->shape[k], k + 1 < t->ndim ? "," : "");
    printf(")\n");
    int more=0;

    if (t->ndim==0) {

    }
    do {
        printf("%8.3f", *tensor_at(t, idx));
        more =tensor_next_index(t,idx);
        int z = 0;
        while (z < t->ndim && idx[t->ndim - 1 - z] == 0) z++;
        for (int n = 0; n < z; n++) printf("\n");
    }while(more);
    if (t->ndim == 0) printf("\n");
}

int tensor_is_contiguous(const Tensor *t) {
    assert(t->ndim>=0 && t->ndim<=TENSOR_MAX_DIMS);
    int s=1;
    for (int k=t->ndim-1; k>=0; k--) {
       if ( t->strides[k] != s) return 0; // false
        s *= t->shape[k];
    }
    return 1; // true

}


Tensor tensor_reshape(Tensor t, int ndim, const int *shape) {
    assert(tensor_is_contiguous(&t));
    assert(ndim>=0 && ndim<=TENSOR_MAX_DIMS);
    Tensor u= tensor_make(t.data, ndim, shape); // make a new tensor with the same data, but different shape.
    //(no copying data)
    assert(tensor_numel(&u) == tensor_numel(&t));
    return u;
}

Tensor tensor_make(float *data, int ndim, const int *shape) {
    assert(ndim>=0 && ndim<=TENSOR_MAX_DIMS);
    Tensor t = {0};
    t.data = data;
    t.ndim = ndim;
    for (int k=0; k<ndim; k++) {
        assert(shape[k]>0);
        t.shape[k] = shape[k];
    }
    tensor_contiguous_strides(&t);
    return t;
}

//If it’s still inside its axis, stop
int tensor_next_index(const Tensor *t,  int *idx) {
    assert(t->ndim>=0 && t->ndim<=TENSOR_MAX_DIMS);
    if (t->ndim==0) return 0; // if t is scalar (ndim=0)
    int k=t->ndim-1;
    do {
        if (idx[k]<t->shape[k]-1) {
            idx[k]++;
            return 1;
        }
        idx[k]=0;
        k--;
    }while (k>=0);
    return 0;
}


int tensor_is_same_shape(const Tensor *a, const Tensor *b) {
    assert(a->ndim>=0 && a->ndim<=TENSOR_MAX_DIMS);
    assert(b->ndim>=0 && b->ndim<=TENSOR_MAX_DIMS);
    if (a->ndim!=b->ndim) return 0;
    for (int k=0; k<a->ndim; k++) if (a->shape[k]!=b->shape[k]) return 0;
    return 1;
}


int tensor_ok_if_same_buffer(const Tensor *a, const Tensor *b) {
    assert(a->ndim>=0 && a->ndim<=TENSOR_MAX_DIMS);
    assert(b->ndim>=0 && b->ndim<=TENSOR_MAX_DIMS);
    if (a->ndim != b->ndim) return 0;
    if (a->data!=b->data) return 1;
    for (int k=0; k<a->ndim; k++) {
        if (a->strides[k]!=b->strides[k]) return 0;
    }
    return 1;
}


Tensor tensor_broadcast(Tensor t, int ndim, const int *shape) {
    assert(0<=t.ndim && t.ndim<=ndim && ndim<=TENSOR_MAX_DIMS);
    Tensor u = {0};
    u.ndim = ndim;
    u.data = t.data;
    const int off=ndim-t.ndim;
    for (int k=0; k<ndim; k++) {
        u.shape[k] = shape[k];
        if (k<off) {
            u.strides[k]=0;
            continue;
        }
        int src=k-off;
        if (t.shape[src]==shape[k]) {
            u.strides[k]=t.strides[src];
        }
        else {
            assert(t.shape[src]==1);
            u.strides[k]=0;
        }
    }
    return u;
}

int tensor_is_writable(const Tensor *t) {
    for (int i=0; i<t->ndim; i++) if (t->shape[i]>1&& t->strides[i]==0) return 0;
    return 1;
}
