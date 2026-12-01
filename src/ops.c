//
// Created by Mustafa on 28/10/2026.
//

#include "ops.h"
#include <assert.h>



#define COMPOSED_MAX_P 65536

////
/// Operations only write to a memory and do not allocate memory by themselves
/// uhh can we actually mandate it to a class in C? Would be a nice feature if
/// it does exist.
///


void tensor_map(Tensor *out, const Tensor *a ,UnaryFn f) {
    assert(tensor_is_same_shape(out,a));
    assert(tensor_ok_if_same_buffer(out,a));
    assert(tensor_is_writable(out));
    int idx[TENSOR_MAX_DIMS]={0};
    do {
        *tensor_at(out,idx) = f(*tensor_at(a, idx));
    }while (tensor_next_index(a, idx));
}

void tensor_zip(Tensor *out, const Tensor *a, const Tensor *b, BinaryFn f) {
    assert(tensor_is_same_shape(out,a));
    assert(tensor_is_same_shape(out,b));
    assert(tensor_ok_if_same_buffer(out,a));
    assert(tensor_ok_if_same_buffer(out,b));
    assert(tensor_is_writable(out));
    int idx[TENSOR_MAX_DIMS]={0};
    do {
        *tensor_at(out,idx) = f(*tensor_at(a, idx), *tensor_at(b, idx));
    }while (tensor_next_index(a, idx));
}


void tensor_reduce(Tensor *out, const Tensor *a, int axis ,BinaryFn f) {
   // assert(tensor_is_same_shape(out,a)); THIS IS NOT NEEDED HERE BRUH
    assert(axis>=0 && axis<a->ndim);
    assert(out->shape[axis]==1);
    assert(a->ndim==out->ndim); // both are the same dimensions, we reduce a dimension to 1 not,
    // crush it like a kernel.
    assert(out->data!=a->data); //out must be a different bufferr
    assert(tensor_is_writable(out));
    for (int i=0;i<out->ndim;++i) assert(out->shape[i]==a->shape[i] || i==axis);

    int idx[TENSOR_MAX_DIMS]={0};
    int along = a->shape[axis];

    do {
        float acc =*tensor_at(a,idx);
        for (int i=1;i<along;++i) {
            idx[axis]=i;
            acc = f(acc,*tensor_at(a,idx));
        }
        idx[axis]=0;
        *tensor_at(out,idx) = acc;
    }while (tensor_next_index(out, idx));

}


static float mul(float x, float y) { return x * y; }
static float add(float x, float y) { return x + y; }
//This one is meant for the broad understanding I had of the multiplication
// grossly inefficient though

/////
///Basically be aware using composed. It can result in stack overflow due to ephemeral construction of P.
///If ever testing on a large matrix, consider making a method that keeps the data for P as a parameter.
///This makes the data store on the heap? I think so. maybe, who knows.
///
///The size of 65,536 floats is 262,144 bytes, which equals exactly 256 KB (or 0.25 MB)
void tensor_matmul_composed(Tensor *out,  const Tensor *a, const  Tensor *b) {

    // figure out the i j and k
    int i = a->shape[0];
    int k = a->shape[1];
    int j = b->shape[1];
    assert((long)i*j*k<=COMPOSED_MAX_P);
    assert(b->shape[0] == k);
    int p_shape[] = {i,j,k};

    //now prepare A
    int m_a[]={i,1,k};
    Tensor med_A = tensor_reshape(*a,3,m_a);
    Tensor A = tensor_broadcast(med_A,3,p_shape);
    //now prepare B
    //int m_b[]={j,k,1};
    Tensor med_B = tensor_transpose(*b,0,1);
    Tensor B = tensor_broadcast(med_B,3,p_shape);

    //multiply them to get p
    float data[i*j*k];
    Tensor p = tensor_make(data,3,p_shape);

    tensor_zip(&p,&A,&B,mul);
    Tensor out3 = tensor_reshape(*out,3,(int[]){i,j,1});
    tensor_reduce(&out3, &p, 2,add );

}

void tensor_matmul_naive(Tensor *out, const Tensor *a, const Tensor *b) {
    assert(a->ndim==2 && b->ndim==2);
    assert(a->shape[1]==b->shape[0]);
    assert(out->ndim==2);
    assert(out->shape[0]==a->shape[0]);
    assert(out->shape[1]==b->shape[1]);
    assert(out->data!=a->data);
    assert(out->data!=b->data);
    assert(tensor_is_writable(out));
    const int along = a->shape[1];
    int idx[2]={0,0};

    //There is a reason to this madness. basically tensor_at as asserts and
    // a loop. this means for incredibly large matrices, I will be doing redundant
    // steps just to get my index. rather than that let us use the Concent dials (or Clockwork planet for weebs)
    // and manually get the pointer to our index using strides. I need to squeeze as
    // much efficiency as possible.
    do {
        float acc=0;
        for (int k=0;k<along;++k) {
            acc+=
                a->data[(long)idx[0]*a->strides[0]+(long)k*a->strides[1]] *
                    b->data[(long)k*b->strides[0]+(long)idx[1]*b->strides[1]];
        }
        out->data[(long)idx[0]*out->strides[0]+(long)idx[1]*out->strides[1]]
        = acc;
    }while (tensor_next_index(out,idx));

}


///This one uses the Tensor_at. I will be doing tests on timing these three methods. Oh also I will compare it against macos's
/// methods.
void tensor_matmul_ref(Tensor *out, const Tensor *a, const Tensor *b) {
    assert(a->ndim==2 && b->ndim==2);
    assert(a->shape[1]==b->shape[0]);
    assert(out->ndim==2);
    assert(out->shape[0]==a->shape[0]);
    assert(out->shape[1]==b->shape[1]);
    assert(out->data!=a->data);
    assert(out->data!=b->data);
    assert(tensor_is_writable(out));
    const int along = a->shape[1];
    int idx[2]={0,0};
    int idx_a[2]={0,0};
    int idx_b[2]={0,0};
    do {
        float acc=0;
        idx_a[0]=idx[0]; idx_b[1]=idx[1];
        for (int k=0;k<along;++k) {
           idx_a[1]=k; idx_b[0]=k;
        acc+= *tensor_at(a,idx_a) * *tensor_at(b,idx_b);
        }
        *tensor_at(out,idx) = acc;

    }while (tensor_next_index(out,idx));



}
