//
// Created by Mustafa on 05/10/2026.
//

#include "test_tensor.h"


#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include "tensor.h"
#include "ops.h"

// Guard checks. Each MUST abort. Set to 1, rebuild, confirm the abort,
// read the assert message, set back to 0.
#define CHECK_GUARD 0

static float add(float x, float y) { return x + y; }
void tensor_test() {
    /*
     *Testing contigous strides
     */
    Tensor t= {0};
    t.ndim=3;
    t.shape[0]=2; t.shape[1]=3; t.shape[2]=4;
    tensor_contiguous_strides(&t);
    assert(tensor_numel(&t) == 24);
    assert(t.strides[0]==12 && t.strides[1]==4 && t.strides[2]==1);


    Tensor e = {0};
    e.ndim = 2;
    e.shape[0] = 50257; e.shape[1] = 768;
    tensor_contiguous_strides(&e);
    assert(tensor_numel(&e) == 50257L * 768);
    assert(e.strides[0] == 768 && e.strides[1] == 1);

    Tensor s = {0}; // scalar
    tensor_contiguous_strides(&s);
    assert(tensor_numel(&s) == 1);



    /*
     *Testing tensor_at
     */
    float buf[24];
    for (int i = 0; i < 24; i++) buf[i] = (float)i;   // truth, written directly
    Tensor a = { .data = buf, .ndim = 3, .shape = {2, 3, 4} };
    tensor_contiguous_strides(&a);
    int n = 0;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 4; k++)
                assert(*tensor_at(&a, (int[]){i, j, k}) == (float)n++);

    *tensor_at(&a, (int[]){1, 0, 2}) = -1.0f;
    assert(*tensor_at(&a, (int[]){1, 0, 2}) == -1.0f);


    /*
     *Testing tensor_transpose
     */

    float buf2[12];
    for (int i = 0; i < 12; i++) buf2[i] = (float)i;

    Tensor transp = { .data = buf2, .ndim = 3, .shape = {2, 2, 3} };
    tensor_contiguous_strides(&transp);

    Tensor transp2 = tensor_transpose(transp, 1, 2); // the shape will be (2, 3, 2)

    assert(tensor_numel(&transp2) == tensor_numel(&transp));

    assert(*tensor_at(&transp2, (int[]){0, 0, 1}) == 3.0f);
    assert(*tensor_at(&transp2, (int[]){0, 2, 0}) == 2.0f);
    assert(*tensor_at(&transp2, (int[]){1, 1, 1}) == 10.0f);

    for (int i=0; i<2;i++)
        for (int j=0; j<3;j++)
            for (int k=0; k<2;k++)
                assert(*tensor_at(&transp2, (int[]){i, j, k})==*tensor_at(&transp,(int[]){i,k,j}));

    assert(transp.shape[1] == 2 && transp.shape[2] == 3);
    assert(transp.strides[1] == 3 && transp.strides[2] == 1);

    *tensor_at(&transp2, (int[]){0, 2, 1}) = -1.0f;
    assert(*tensor_at(&transp, (int[]){0, 1, 2}) == -1.0f);


    float buffer[12];
    for (int i=0; i<12; i++) buffer[i] = (float)i;
    Tensor reader = { .data = buffer, .ndim = 3, .shape = {2, 2, 3} };
    tensor_contiguous_strides(&reader);

    Tensor reader2 = tensor_transpose(reader, 1, 2); // the shape will be (2, 3, 2)
    assert(tensor_is_contiguous(&reader)  == 1);
    assert(tensor_is_contiguous(&reader2) == 0);
    printf("We have transposed reader\n");


    float dbuf[12];
    for (int i = 0; i < 12; i++) dbuf[i] = (float)i;
    Tensor d ={.data=dbuf, .ndim=3, .shape = {2, 2, 3} };

    tensor_contiguous_strides(&d);

    Tensor dd = tensor_transpose(tensor_transpose(d,1,2), 1, 2);
    assert(d.ndim==dd.ndim);
    assert(d.data==dd.data);
    for (int k = 0; k < d.ndim; k++) {
        assert(d.shape[k]==dd.shape[k]);
        assert(d.strides[k] == dd.strides[k]);
    }
    assert(tensor_is_contiguous(&dd)==1);



    /*
     *Testing tensor_print
     */
    tensor_print(&reader2, "reader");




    /*
     *Testing tensor_reshape
     */
    float buf3[24];
    for (int i = 0; i < 24; i++) buf3[i] = (float)i;

    Tensor t2 = { .data = buf3, .ndim = 3, .shape = {2, 3, 4} };
    tensor_contiguous_strides(&t2);

    Tensor u = tensor_reshape(t2, 2, (int[]){6, 4});

    assert(u.data == t2.data);                        // same memory
    assert(tensor_numel(&u) == tensor_numel(&t2));    // same count
    assert(u.ndim == 2 && u.shape[0] == 6 && u.shape[1] == 4);

    int n2 = 0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 4; j++)
            assert(*tensor_at(&u, (int[]){i, j}) == (float)n2++);

    Tensor v = tensor_reshape(u, 3, (int[]){2, 3, 4});
    assert(v.ndim == t2.ndim);
    for (int k = 0; k < t2.ndim; k++) {
        assert(v.shape[k]   == t2.shape[k]);
        assert(v.strides[k] == t2.strides[k]);
    }


    // B=2, T=3, C=6, split into H=3 heads of hs=2. No two sizes alike.
    float hbuf[36];
    for (int i = 0; i < 36; i++) hbuf[i] = (float)i;
    Tensor act = { .data = hbuf, .ndim = 3, .shape = {2, 3, 6} };
    tensor_contiguous_strides(&act);
    assert(act.strides[0] == 18 && act.strides[1] == 6 && act.strides[2] == 1);

    Tensor heads = tensor_reshape(act, 4, (int[]){2, 3, 3, 2});
    assert(heads.strides[0] == 18 && heads.strides[1] == 6 &&
           heads.strides[2] ==  2 && heads.strides[3] == 1);

    for (int b = 0; b < 2; b++)
        for (int q = 0; q < 3; q++)
            for (int h = 0; h < 3; h++)
                for (int k = 0; k < 2; k++)
                    assert(*tensor_at(&heads, (int[]){b, q, h, k}) ==
                           *tensor_at(&act,   (int[]){b, q, h * 2 + k}));


    Tensor bh = tensor_transpose(heads, 1, 2);        // (B, H, T, hs)
    assert(bh.shape[1] == 3 && bh.shape[2] == 3);     // H and T both 3, unhelpfully
    assert(bh.strides[1] == 2 && bh.strides[2] == 6);
    assert(tensor_is_contiguous(&bh) == 0);

    for (int b = 0; b < 2; b++)
        for (int h = 0; h < 3; h++)
            for (int q = 0; q < 3; q++)
                for (int k = 0; k < 2; k++)
                    assert(*tensor_at(&bh,    (int[]){b, h, q, k}) ==
                           *tensor_at(&heads, (int[]){b, q, h, k}));


    // Tensor make test
    Tensor t3 = tensor_make(hbuf, 3, (int[]){2, 3, 6});
    assert(tensor_is_contiguous(&t3)==1);
    assert(tensor_numel(&t3)==36);
    assert(t3.ndim==3);
    assert(t3.shape[0]==2 && t3.shape[1]==3 && t3.shape[2]==6);
    assert(t3.strides[0]==18 && t3.strides[1]==6 && t3.strides[2]==1);
    assert(t3.data==hbuf);



    //tensor next index test

    Tensor t4 = tensor_make(NULL, 2, (int[]){3, 2});

    int expected[6][2] = {{0,0},{0,1},{1,0},{1,1},{2,0},{2,1}};
    int idx[TENSOR_MAX_DIMS]={0,0,0,0};
    int step=1;

    while (step<6) {

        int x= tensor_next_index(&t4, idx);
        assert(x);
        assert(idx[0]==expected[step][0] && idx[1]==expected[step][1]);


        step++;
    }

    int more = tensor_next_index(&t4, idx);
    assert(!more);
    assert(idx[0]==expected[0][0] && idx[1]==expected[0][1]);


    //The broadcast test
    {
        float bias[]={10,20,30};
        Tensor bias_tensor=tensor_make(bias,1,(int[]){3});
        Tensor a = tensor_broadcast(bias_tensor, 2, (int[]){2, 3});
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assert(*tensor_at(&a, (int[]){i, j}) == *tensor_at(&bias_tensor,(int[]){j}));
            }
        }
        assert(a.ndim==2);
        assert(a.shape[0]==2 && a.shape[1]==3);
        assert(a.strides[0]==0 && a.strides[1]==1);
        assert(!tensor_is_contiguous(&a));

        float col[]={1,2};
        Tensor col_tensor=tensor_make(col,2,(int[]){2,1});
        Tensor b= tensor_broadcast(col_tensor, 3, (int[]){3,2,5});
        for (int i = 0; i < 3; i++) {
         for (int j = 0; j < 2; j++) {
             for (int k = 0; k < 5; k++) {
                 assert(*tensor_at(&b, (int[]){i, j, k}) == *tensor_at(&col_tensor,(int[]){j,0}));
             }
         }
        }
        assert(b.strides[0]==0);
        assert(b.strides[1]==1);
        assert(b.strides[2]==0);


        float x=7;
        Tensor x_tensor=tensor_make(&x,0,NULL);
        Tensor c= tensor_broadcast(x_tensor, 2, (int[]){3,2,5});
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 2; j++) {
                for (int k = 0; k < 5; k++) {
                    assert(*tensor_at(&c, (int[]){i, j, k}) == 7);
                }
            }
        }
        assert(c.strides[0]==0);
        assert(c.strides[1]==0);
        assert(c.strides[2]==0);


        float datap[]={1,2,3,4,5,6};
        Tensor datap_tensor=tensor_make(datap,2,(int[]){2,3});
        Tensor d= tensor_broadcast(datap_tensor, 2, (int[]){2,3});
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assert(*tensor_at(&d, (int[]){i, j}) == *tensor_at(&datap_tensor,(int[]){i,j}));
            }
        }
        assert(d.strides[0]==3);
        assert(d.strides[1]==1);

        float dtr[]={1,2,3,4,5,6};
        Tensor dtr_tensor=tensor_make(dtr,2,(int[]){2,3});
        Tensor dtrtranspose= tensor_transpose(dtr_tensor,0,1);
        Tensor e = tensor_broadcast(dtrtranspose, 3, (int[]){4,3,2});
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 2; k++) {
                    assert(*tensor_at(&e, (int[]){i, j, k}) == *tensor_at(&dtrtranspose,(int[]){j,k}));
                }
            }
        }

        //see if it works with zip
        // float bias[]={10,20,30};
        //Tensor bias_tensor=tensor_make(bias,1,(int[]){3});
        //Tensor a = tensor_broadcast(bias_tensor, 2, (int[]){2, 3});

        float adding[] = {1, 2, 3, 4, 5, 6};
        Tensor adding_tensor = tensor_make(adding, 2, (int[]){2, 3});
        float summing[6];
        Tensor summing_tensor = tensor_make(summing, 2, (int[]){2,3});
        tensor_zip(&summing_tensor,&adding_tensor,&a,add);
        float expected_summing[6] = {11, 22, 33,14,25 , 36};
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assert(*tensor_at(&summing_tensor, (int[]){i, j}) == expected_summing[i * 3 + j]);
            }
        }

        //addition table
        //float col[]={1,2};
        //Tensor col_tensor=tensor_make(col,2,(int[]){2,1});
        //Tensor b= tensor_broadcast(col_tensor, 2, (int[]){3,2,5});

        // float bias[]={10,20,30};
        // Tensor bias_tensor=tensor_make(bias,1,(int[]){3});
        // Tensor a = tensor_broadcast(bias_tensor, 2, (int[]){2, 3});

        Tensor bs= tensor_make(col,2,(int[]){2,1});
        Tensor bsb= tensor_broadcast(bs, 2, (int[]){2,3});
        tensor_zip(&summing_tensor,&a,&bsb,add);
        float expected_summing2[6] = {11, 21,31, 12, 22, 32};
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assert(*tensor_at(&summing_tensor, (int[]){i, j}) == expected_summing2[i * 3 + j]);
            }
        }
    }


#if CHECK_GUARD == 1
    tensor_reshape(act, 2, (int[]){5, 5});        // 25 != 36, too many
#elif CHECK_GUARD == 2
    tensor_reshape(act, 2, (int[]){2, 3});        // 6 != 36, too few
#elif CHECK_GUARD == 3
    tensor_reshape(bh, 1, (int[]){36});           // not contiguous
#elif CHECK_GUARD == 4
    tensor_at(&act, (int[]){0, 0, 99});           // index out of range
#endif


    printf("test_tensor: all passed\n");


}