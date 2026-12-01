//
// Created by Mustafa on 28/10/2026.
//

#include "test_ops.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

#include "ops.h"



#define CHECK_GUARD 0


static float max(float x, float y) { return x > y ? x : y; }
static float add(float x, float y) { return x + y; }
static float sq(float x)       { return x * x; }
static float identity(float x) { return x; }
void ops_test() {
    //make the Tensor
    float data[6];
    for (int i=0; i<6; i++) data[i]=i;

    Tensor a=tensor_make(data, 2,(int[]){3,2});
    float out_data[6];

    Tensor out = tensor_make(out_data, 2, (int[]){3, 2});

    tensor_map(&out,&a,sq);


    for (int i = 0; i < 6; i++) {
        assert(out.data[i] == sq(a.data[i]));
        // Verify that output matches the square of input.
    }

    Tensor at= tensor_transpose(a,0,1);
    float o2[6];
    Tensor out2 = tensor_make(o2, 2, (int[]){2, 3});
    tensor_map(&out2,&at,sq);

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            assert(*tensor_at(&out2,(int[]){i,j}) == sq(*tensor_at(&at,(int[]){i,j})));
        }
        // Verify that output matches the square of input, transposed. (i.e. the transpose of the transpose of the input
    }
    float expect[6] = {0, 4, 16, 1, 9, 25};
    for (int i = 0; i < 6; i++) assert(o2[i] == expect[i]);


    float o3[6]={-1,-1,-1,-1,-1,-1};

    Tensor outT = tensor_transpose(tensor_make(o3, 2, (int[]){2, 3}),0,1);
    tensor_map(&outT,&a,sq);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 2; j++)
            assert(*tensor_at(&outT, (int[]){i, j}) == sq(*tensor_at(&a, (int[]){i, j})));

    float expect3[6] = {0, 4, 16, 1, 9, 25};
    for (int i = 0; i < 6; i++) assert(o3[i] == expect3[i]);

    float data4[4]={1,2,3,4};
    Tensor a4=tensor_make(data4,2,(int[]){2,2});
    Tensor v= a4;
    tensor_map(&v,&a4,sq);

    // Tests for zip

    float buffer[6]={1,2,3,4,5,6};
    Tensor b=tensor_make(buffer,2,(int[]){3,2});
    float buffer2[6]={0,1,2,3,4,5};
    Tensor c=tensor_make(buffer2,2,(int[]){3,2});
    float buffer_out[6];
    Tensor out4=tensor_make(buffer_out,2,(int[]){3,2});
    tensor_zip(&out4,&b,&c,add);
    float check[6]={1,3,5,7,9,11};
    for (int i=0; i<6; i++) assert(out4.data[i]==check[i]);


    Tensor ctranspose=tensor_transpose(c,0,1);
    float buffer3[6];
    Tensor d=tensor_make(buffer3,2,(int[]){2,3});
    Tensor btranspose=tensor_transpose(b,0,1);
    tensor_zip(&d,&ctranspose,&btranspose,add);
    for (int i=0;i<2;++i) {
        for (int j=0;j<3;++j) {
            assert(*tensor_at(&d,(int[]){i,j})==add(*tensor_at(&ctranspose,(int[]){i,j}),*tensor_at(&btranspose,(int[]){i,j})));
        }
    }


    float lhs_buf[6] = {10, 20, 30, 40, 50, 60};
    Tensor lhs   = tensor_make(lhs_buf, 2, (int[]){3, 2});   // [[10,20],[30,40],[50,60]]
    Tensor lhs_t = tensor_transpose(lhs, 0, 1);              // (2,3): [[10,30,50],[20,40,60]]

    float rhs_buf[6] = {1, 2, 3, 4, 5, 6};
    Tensor rhs = tensor_make(rhs_buf, 2, (int[]){2, 3});     // [[1,2,3],[4,5,6]], contiguous

    float res_buf[6] = {-1, -1, -1, -1, -1, -1};
    Tensor res = tensor_make(res_buf, 2, (int[]){2, 3});

    tensor_zip(&res, &lhs_t, &rhs, add);

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            assert(*tensor_at(&res, (int[]){i, j}) ==
                   add(*tensor_at(&lhs_t, (int[]){i, j}), *tensor_at(&rhs, (int[]){i, j})));
        }
    }
    float want[6] = {11, 32, 53, 24, 45, 66};                // worked out by hand
    for (int i = 0; i < 6; i++) {
        assert(res_buf[i] == want[i]);
    }

    // OMG I NEVER KNEW I COULD REUSE NAMES LIKE THATTT

    {
        float lhs_buf[6] = {1, 2, 3, 4, 5, 6};
        float rhs_buf[6] = {10, 20, 30, 40, 50, 60};
        Tensor lhs = tensor_make(lhs_buf, 2, (int[]){3, 2});     // [[1,2],[3,4],[5,6]]
        Tensor rhs = tensor_make(rhs_buf, 2, (int[]){3, 2});     // [[10,20],[30,40],[50,60]]

        float res_buf[6] = {-1, -1, -1, -1, -1, -1};
        Tensor res_grid = tensor_make(res_buf, 2, (int[]){2, 3});
        Tensor res_t    = tensor_transpose(res_grid, 0, 1);      // (3,2), strides (1,3)

        tensor_zip(&res_t, &lhs, &rhs, add);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 2; j++) {
                assert(*tensor_at(&res_t, (int[]){i, j}) ==
                       add(*tensor_at(&lhs, (int[]){i, j}), *tensor_at(&rhs, (int[]){i, j})));
            }
        }
        // sum is [[11,22],[33,44],[55,66]]; res_t[i][j] lives at res_buf[j*3 + i]
        float want[6] = {11, 33, 55, 22, 44, 66};
        for (int i = 0; i < 6; i++) {
            assert(res_buf[i] == want[i]);
        }
    }

    //residual add

    {
        float lhs_buf[6] = {1, 2, 3, 4, 5, 6};
        float rhs_buf[6] = {10, 20, 30, 40, 50, 60};
        Tensor lhs = tensor_make(lhs_buf, 2, (int[]){3, 2});
        Tensor rhs = tensor_make(rhs_buf, 2, (int[]){3, 2});

        tensor_zip(&lhs, &lhs, &rhs, add);

        float want[6] = {11, 22, 33, 44, 55, 66};
        for (int i = 0; i < 6; i++) {
            assert(lhs_buf[i] == want[i]);
        }
        for (int i = 0; i < 6; i++) {
            assert(rhs_buf[i] == (float)(10 * (i + 1)));   // rhs untouched
        }
    }


    {
        float lhs_buf[6] = {1, 2, 3, 4, 5, 6};
        float rhs_buf[6] = {10, 20, 30, 40, 50, 60};
        Tensor lhs = tensor_make(lhs_buf, 2, (int[]){3, 2});
        Tensor rhs = tensor_make(rhs_buf, 2, (int[]){3, 2});

        Tensor lhs_copy = lhs;                          // out shares a buffer with a
        tensor_zip(&lhs_copy, &lhs, &rhs, add);
        float want_a[6] = {11, 22, 33, 44, 55, 66};
        for (int i = 0; i < 6; i++) {
            assert(lhs_buf[i] == want_a[i]);
        }

        Tensor rhs_copy = rhs;                          // out shares a buffer with b
        tensor_zip(&rhs_copy, &lhs, &rhs, add);         // lhs is now {11,...,66}
        float want_b[6] = {21, 42, 63, 84, 105, 126};
        for (int i = 0; i < 6; i++) {
            assert(rhs_buf[i] == want_b[i]);
        }
    }






    /////
    ///Test for reduction
    ///
    {
        float data[]= {1,5,2,7,3,9};
        Tensor a=tensor_make(data,2,(int[]){2,3});
        float out_data[2];
        Tensor out=tensor_make(out_data,2,(int[]){2,1});
        tensor_reduce(&out,&a, 1,add);
        float want[2]={8,19};
        for (int i=0;i<2;++i) assert(out.data[i]==want[i]);
        tensor_print(&out,"output for reducing along axis 1 with addition");


        float out_data2[3];
        Tensor out2=tensor_make(out_data2,2,(int[]){1,3});
        tensor_reduce(&out2,&a, 0,max);
        float want2[3]={7,5,9};
        for (int i=0;i<3;++i) assert(out2.data[i]==want2[i]);
        tensor_print(&out2,"output for reducing along axis 0 with max");

        float data2[]={1,2,3,4,5,6};
        Tensor a_med=tensor_make(data2,2,(int[]){3,2});
        Tensor a2 = tensor_transpose(a_med,0,1);
        tensor_print(&a2,"transposed a");

        float out_data3[2];
        Tensor out3=tensor_make(out_data3,2,(int[]){2,1});
        tensor_reduce(&out3,&a2, 1,add);
        float want3[2]={9,12};
        for (int i=0;i<2;++i) assert(out3.data[i]==want3[i]);
        tensor_print(&out3,"output for reducing along axis 1 with addition on a transposed matrix");

        float data3[24];
        for (int i=0;i<24;++i) data3[i]=i;
        Tensor a3=tensor_make(data3,3,(int[]){2,3,4});
        float out_data4[8];
        Tensor out4=tensor_make(out_data4,3,(int[]){2,1,4});
        tensor_reduce(&out4,&a3, 1,add);
        float want4[]={12,15,18,21,48,51,54,57};
        for (int i=0;i<8;++i) assert(out4.data[i]==want4[i]);
        tensor_print(&out4,"output for reducing along axis 1 with addition on a 3D matrix");

        float data4[]={7,8,9};
        Tensor a4=tensor_make(data4,2,(int[]){3,1});
        float out_data5[3];
        Tensor out5=tensor_make(out_data5,2,(int[]){3,1});
        tensor_reduce(&out5,&a4, 1,add);
        tensor_print(&out5,"output for reducing that does not change anything");
    }

    ///
    ///Testing the matmul reference one, it will be used to compare the
    ///other two's performance
    ///
    {
        float data_a[6]={1,2,3,4,5,6};
        float data_b[12]={1,0,2,-1,3,1,0,2,0,2,1,1};
        Tensor a=tensor_make(data_a,2,(int[]){2,3});
        Tensor b=tensor_make(data_b,2,(int[]){3,4});
        float out_data[8];
        Tensor out=tensor_make(out_data,2,(int[]){2,4});
        tensor_matmul_ref(&out,&a,&b);
        float want[]={7 ,8 ,5 ,6 ,19 ,17 ,14, 12};
        for (int i=0;i<8;++i) assert(out.data[i]==want[i]);
        tensor_print(&out,"output for matmul reference");

        //check for transpose
        Tensor b_t = tensor_make(data_b,2,(int[]){4,3});
        Tensor b_tT=tensor_transpose(b_t,0,1);
        float out_data_t[8];
        Tensor out_t=tensor_make(out_data_t,2,(int[]){2,4});
        tensor_matmul_ref(&out_t,&a,&b_tT);
        float want_t[]={7 ,8 ,4 ,7 , 16 ,17, 10, 19};
        for (int i=0;i<8;++i) assert(out_t.data[i]==want_t[i]);
        printf(" Reference works with transpose as well\n");
    }

////
///The test for naive
    {
        //matrix product
        float data_a[7*13];
        for (int i=0;i<7*13;++i) data_a[i]=i+4;
        float data_b[13*5];
        for (int i=0;i<13*5;++i) data_b[i]=i+1;
        Tensor a=tensor_make(data_a,2,(int[]){7,13});
        Tensor b=tensor_make(data_b,2,(int[]){13,5});
        float out_data[7*5];
        Tensor out=tensor_make(out_data,2,(int[]){7,5});
        tensor_matmul_naive(&out,&a,&b);

        float out_data_ref[7*5];
        Tensor out_ref=tensor_make(out_data_ref,2,(int[]){7,5});
        tensor_matmul_ref(&out_ref,&a,&b);
        for (int i=0;i<7*5;++i) assert(out_data_ref[i]==out_data[i]);
        printf("Naive matrix product and reference match.\n");


        //dot product
        float data_a2[13];
        for (int i=0;i<13;++i) data_a2[i]=i+1;
        float data_b2[13];
        for (int i=0;i<13;++i) data_b2[i]=i+3;
        Tensor a2=tensor_make(data_a2,2,(int[]){1,13});
        Tensor b2=tensor_make(data_b2,2,(int[]){13,1});
        float out_data2[1];
        Tensor out2=tensor_make(out_data2,2,(int[]){1,1});
        tensor_matmul_naive(&out2,&a2,&b2);

        float out_data_ref2[1];
        Tensor out_ref2=tensor_make(out_data_ref2,2,(int[]){1,1});
        tensor_matmul_ref(&out_ref2,&a2,&b2);
        for (int i=0;i<1;++i) assert(out_data_ref2[i]==out_data2[i]);
        printf("Naive dot product and reference match.\n");


        // outer product
        float data_a3[13];
        for (int i=0;i<13;++i) data_a3[i]=i+1;
        float data_b3[12];
        for (int i=0;i<12;++i) data_b3[i]=i-1;
        Tensor a3=tensor_make(data_a3,2,(int[]){13,1});
        Tensor b3=tensor_make(data_b3,2,(int[]){1,12});
        float out_data3[12*13];
        Tensor out3=tensor_make(out_data3,2,(int[]){13,12});
        tensor_matmul_naive(&out3,&a3,&b3);

        float out_data_ref3[12*13];
        Tensor out_ref3=tensor_make(out_data_ref3,2,(int[]){13,12});
        tensor_matmul_ref(&out_ref3,&a3,&b3);
        for (int i=0;i<12*13;++i) assert(out_data_ref3[i]==out_data3[i]);
        printf("Naive outer product and reference match.\n");


        // transpose view
        Tensor b_t = tensor_make(data_b,2,(int[]){5,13});
        Tensor b_tT=tensor_transpose(b_t,0,1);
        float out_data_t[7*5];
        Tensor out_t=tensor_make(out_data_t,2,(int[]){7,5});
        tensor_matmul_naive(&out_t,&a,&b_tT);
        float out_data_ref_t[7*5];
        Tensor out_ref_t=tensor_make(out_data_ref_t,2,(int[]){7,5});
        tensor_matmul_ref(&out_ref_t,&a,&b_tT);
        for (int i=0;i<7*5;++i) assert(out_ref_t.data[i]==out_t.data[i]);
        printf("Naive on transpose and reference on match\n");
        printf("Naive and reference agree\n");
    }


    ///
    ///Tensore composed
    ///
    {
         //matrix product
        float data_a[7*13];
        for (int i=0;i<7*13;++i) data_a[i]=i+4;
        float data_b[13*5];
        for (int i=0;i<13*5;++i) data_b[i]=i+1;
        Tensor a=tensor_make(data_a,2,(int[]){7,13});
        Tensor b=tensor_make(data_b,2,(int[]){13,5});
        float out_data[7*5];
        Tensor out=tensor_make(out_data,2,(int[]){7,5});
        tensor_matmul_composed(&out,&a,&b);

        float out_data_ref[7*5];
        Tensor out_ref=tensor_make(out_data_ref,2,(int[]){7,5});
        tensor_matmul_ref(&out_ref,&a,&b);
        for (int i=0;i<7*5;++i) assert(out_data_ref[i]==out_data[i]);
        printf("Composed matrix product and reference match.\n");


        //dot product
        float data_a2[13];
        for (int i=0;i<13;++i) data_a2[i]=i+1;
        float data_b2[13];
        for (int i=0;i<13;++i) data_b2[i]=i+3;
        Tensor a2=tensor_make(data_a2,2,(int[]){1,13});
        Tensor b2=tensor_make(data_b2,2,(int[]){13,1});
        float out_data2[1];
        Tensor out2=tensor_make(out_data2,2,(int[]){1,1});
        tensor_matmul_composed(&out2,&a2,&b2);

        float out_data_ref2[1];
        Tensor out_ref2=tensor_make(out_data_ref2,2,(int[]){1,1});
        tensor_matmul_ref(&out_ref2,&a2,&b2);
        for (int i=0;i<1;++i) assert(out_data_ref2[i]==out_data2[i]);
        printf("Composed dot product and reference match.\n");


        // outer product
        float data_a3[13];
        for (int i=0;i<13;++i) data_a3[i]=i+1;
        float data_b3[12];
        for (int i=0;i<12;++i) data_b3[i]=i-1;
        Tensor a3=tensor_make(data_a3,2,(int[]){13,1});
        Tensor b3=tensor_make(data_b3,2,(int[]){1,12});
        float out_data3[12*13];
        Tensor out3=tensor_make(out_data3,2,(int[]){13,12});
        tensor_matmul_composed(&out3,&a3,&b3);

        float out_data_ref3[12*13];
        Tensor out_ref3=tensor_make(out_data_ref3,2,(int[]){13,12});
        tensor_matmul_ref(&out_ref3,&a3,&b3);
        for (int i=0;i<12*13;++i) assert(out_data_ref3[i]==out_data3[i]);
        printf("Composed outer product and reference match.\n");


        // transpose view
        Tensor b_t = tensor_make(data_b,2,(int[]){5,13});
        Tensor b_tT=tensor_transpose(b_t,0,1);
        float out_data_t[7*5];
        Tensor out_t=tensor_make(out_data_t,2,(int[]){7,5});
        tensor_matmul_composed(&out_t,&a,&b_tT);
        float out_data_ref_t[7*5];
        Tensor out_ref_t=tensor_make(out_data_ref_t,2,(int[]){7,5});
        tensor_matmul_ref(&out_ref_t,&a,&b_tT);
        for (int i=0;i<7*5;++i) assert(out_ref_t.data[i]==out_t.data[i]);
        printf("Composed on transpose and reference on match\n");
        printf("Composed and reference agree\n");
    }



#if CHECK_GUARD==1
    tensor_map(&out2,&a,sq);
#elif CHECK_GUARD==2
   float data2[4];
   Tensor s=tensor_make(data2,2,(int[]){2,2});
   Tensor st = tensor_transpose(s,0,1);
   tensor_map(&s,&st,sq);

#elif CHECK_GUARD==3
    //for data aliasing
    float data3[4]={1,2,3,4};
    Tensor a3=tensor_make(data3,2,(int[]){2,2});
    Tensor out3=tensor_transpose(a3,0,1);
    tensor_map(&out3,&a3,sq);

#elif CHECK_GUARD == 5
    {   // shapes differ: (2,3) with (2,3,4). Must abort on tensor_is_same_shape(out, b).
        float g1[6] = {0}, g2[24] = {0}, g3[6] = {0};
        Tensor ga   = tensor_make(g1, 2, (int[]){2, 3});
        Tensor gb   = tensor_make(g2, 3, (int[]){2, 3, 4});
        Tensor gout = tensor_make(g3, 2, (int[]){2, 3});
        tensor_zip(&gout, &ga, &gb, add);
    }
#elif CHECK_GUARD == 6
{   // out is a's transpose over the SAME buffer. Must abort on tensor_ok_if_same_buffer(out, a).
    float g1[4] = {1, 2, 3, 4}, g2[4] = {10, 20, 30, 40};
    Tensor ga  = tensor_make(g1, 2, (int[]){2, 2});
    Tensor gat = tensor_transpose(ga, 0, 1);
    Tensor gb  = tensor_make(g2, 2, (int[]){2, 2});
    tensor_zip(&gat, &ga, &gb, add);
}
#elif CHECK_GUARD == 7
{   // out is b's transpose over the SAME buffer. Must abort on tensor_ok_if_same_buffer(out, b).
    float g1[4] = {1, 2, 3, 4}, g2[4] = {10, 20, 30, 40};
    Tensor ga  = tensor_make(g1, 2, (int[]){2, 2});
    Tensor gb  = tensor_make(g2, 2, (int[]){2, 2});
    Tensor gbt = tensor_transpose(gb, 0, 1);
    tensor_zip(&gbt, &ga, &gb, add);
}


#elif CHECK_GUARD == 8
//this is for reduction gaurd check
    {
        float data[]={1,2,3,4,5,,6};
        Tensor a=tensor_make(data,2,(int[]){2,3});
        float data[1];
        Tensor out=tensor_make(data,2,(int[]){1,1});
        tensor_reduce(&out,&a, 1,add);
    }
#endif


    // ---------------------------------------------------------------
// GUARDS TO WRITE (carry on the CHECK_GUARD numbering from 8)
// For each one: set CHECK_GUARD to N, rebuild, run, write down the
// exact assert it names, then set CHECK_GUARD back to 0.
// Each guard has a twin: a similar call that must PASS.
//
// tensor_reduce
//  8  a (3,2), out (2,1), axis 1
//       expect: out->shape[i]==a->shape[i] || i==axis
//       twin:   a (2,3), out (2,1), axis 1  (the existing sum test)
//  9  a (2,3), out (2,1), axis 2
//       expect: axis>=0 && axis<a->ndim
//       twin:   the same call with axis 1
// 10  a (2,3), out (2,1,1), axis 1
//       expect: a->ndim==out->ndim
//       note:   NOT out (2): its shape[1] is 0, so an earlier assert fires
//       twin:   out (2,1)
// 11  a (2,3), out = tensor_make(a's buffer, 2, (int[]){2,1}), axis 1
//       expect: out->data!=a->data
//       twin:   out with its own buffer
//
// tensor_matmul_ref (12-15) and tensor_matmul_naive (16-19)
// Same four calls for each, since both have the same asserts.
// 12/16  a (7,13), b (12,5), out (7,5)    K mismatch
//          expect: a->shape[1]==b->shape[0]
// 13/17  a (7,13), b (13,5), out (5,7)    wrong out shape
//          expect: out->shape[0]==a->shape[0]
// 14/18  a, b both (2,2), Tensor o = a;   out shares a's buffer
//          expect: out->data!=a->data
// 15/19  a, b both (2,2), Tensor o = b;   out shares b's buffer
//          expect: out->data!=b->data
// twins: the same calls with K = 13, out (7,5), out in its own buffer
//
// tensor_matmul_composed: write each prediction BEFORE running it
// 20  a (7,13), b (12,5), out (7,5)    predict: ________
// 21  a (7,13), b (13,5), out (5,7)    predict: ________
// 22  a, b both (2,2), Tensor o = a;   predict: ________
//     (one of these three will surprise you)
// 23  a (8,257), b (257,32), out (8,32)
//       expect: (long)i*j*k<=COMPOSED_MAX_P
//       twin (a normal test, must pass): a (8,256), b (256,32),
//       since 8*32*256 = 65536, exactly the limit
// ---------------------------------------------------------------

    printf("test_ops: all passed\n");


}
