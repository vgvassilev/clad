// RUN: %cladclang %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>
class demo;
// declare function before class
double f_mul(demo& obj, double x, double y);
// demo class that has private member
class demo {
private:
    double a;
public:
    demo() : a(2.00) {}
    //standard friend function with body outside class
    friend double f(const demo& obj, double x, double y);
    //friend function with body in class
    friend double f_ref(demo& obj,double x, double y){ 
        double a = obj.a;
        a += (x+y);
        return a;
    };
    // assign friend
    friend double f_mul(demo& obj, double x, double y);
    //friend that returns direct reference to private member
    friend double& f_ret(demo& obj){
        return obj.a;
    };
};
//prototypes
double f_ref(demo& obj,double x, double y);
double& f_ret(demo& obj);

//define f_mul friend that reads private member
double f_mul(demo& obj, double x, double y){
    return obj.a*x*y;
}

//CHECK: double f_mul_darg1(demo &obj, double x, double y) {
//CHECK-NEXT:   demo _d_obj = clad::zero_like(obj);
//CHECK-NEXT:   double _d_x = 1;
//CHECK-NEXT:   double _d_y = 0;
//CHECK-NEXT:   double &_t0 = obj.a;
//CHECK-NEXT:   double _t1 = _t0 * x;
//CHECK-NEXT:   return (_d_obj.a * x + _t0 * _d_x) * y + _t1 * _d_y;
//CHECK-NEXT: }

//CHECK: void f_mul_grad_1_2(demo &obj, double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:   demo _d_obj(clad::zero_like(obj));
//CHECK-NEXT:   {
//CHECK-NEXT:       _d_obj.a += 1 * y * x;
//CHECK-NEXT:       *_d_x += obj.a * 1 * y;
//CHECK-NEXT:       *_d_y += obj.a * x * 1;
//CHECK-NEXT:   }
//CHECK-NEXT: }

double f(const demo& obj, double x, double y) {
    return obj.a + x + y;
}
// plain function that uses f_ret to 
// access a and performs arithmetic on it
double f_ret_out(demo& obj1, double x, double y){
    return f_ret(obj1)*x + (f_ret(obj1)+1.00)*y;
}

int main() {
    //instantiate demo class
    demo obj;
    //case 1: check gradient and differentiate for friend function 
    //declared in class but defined outside
    auto f_dx = clad::differentiate(f,"x");
    auto dx_f = f_dx.execute(obj,3,4);
    auto f_dy = clad::differentiate(f,"y");
    auto dy_f = f_dy.execute(obj,3,4);
    auto f_grad = clad::gradient(f,"x, y");
    double dx_b = 0, dy_b = 0;
    f_grad.execute(obj,3,4,&dx_b,&dy_b); 
    printf("%.2f %.2f\n",dx_b, dx_f); //CHECK-EXEC: 1.00 1.00
    printf("%.2f %.2f\n",dy_b, dy_f); //CHECK-EXEC: 1.00 1.00
    
    //case 2: check gradient and differentiate for friend function 
    //declared and defined inside the class
    auto f_ref_dx = clad::differentiate(f_ref,"x");
    auto dx_f_ref = f_ref_dx.execute(obj,3,4);
    auto f_ref_dy = clad::differentiate(f_ref,"y");
    auto dy_f_ref = f_ref_dy.execute(obj,3,4);
    auto f_ref_grad = clad::gradient(f_ref,"x, y");
    double dx_b_ref = 0, dy_b_ref = 0;
    f_ref_grad.execute(obj,3,4,&dx_b_ref,&dy_b_ref); 
    printf("%.2f %.2f\n",dx_b_ref, dx_f_ref); //CHECK-EXEC: 1.00 1.00
    printf("%.2f %.2f\n",dy_b_ref, dy_f_ref); //CHECK-EXEC: 1.00 1.00
    
    //case 3: check gradient and differentiate for friend function 
    //declared before the class and defined outside the class
    auto f_mul_dx = clad::differentiate(f_mul,"x");
    auto dx_f_mul = f_mul_dx.execute(obj,3,4);
    auto f_mul_dy = clad::differentiate(f_mul,"y");
    auto dy_f_mul = f_mul_dy.execute(obj,3,4);
    auto f_mul_grad = clad::gradient(f_mul,"x, y");
    double dx_b_mul = 0, dy_b_mul = 0;
    f_mul_grad.execute(obj,3,4,&dx_b_mul,&dy_b_mul); 
    printf("%.2f %.2f\n",dx_b_mul, dx_f_mul); //CHECK-EXEC: 8.00 8.00
    printf("%.2f %.2f\n",dy_b_mul, dy_f_mul); //CHECK-EXEC: 6.00 6.00
    
    //case 4: check gradient and differentiate for friend function 
    //that returns a reference to private member 
    auto f_ret_out_dx = clad::differentiate(f_ret_out,"x");
    auto dx_f_ret_out = f_ret_out_dx.execute(obj,3,4);
    auto f_ret_out_dy = clad::differentiate(f_ret_out,"y");
    auto dy_f_ret_out = f_ret_out_dy.execute(obj,3,4);
    auto f_ret_out_grad = clad::gradient(f_ret_out,"x, y");
    double dx_b_ret_out = 0, dy_b_ret_out = 0;
    f_ret_out_grad.execute(obj,3,4,&dx_b_ret_out,&dy_b_ret_out); 
    printf("%.2f %.2f\n",dx_b_ret_out, dx_f_ret_out); //CHECK-EXEC: 2.00 2.00
    printf("%.2f %.2f\n",dy_b_ret_out, dy_f_ret_out); //CHECK-EXEC: 3.00 3.00
    return 0;
}
