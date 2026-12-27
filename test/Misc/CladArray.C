// RUN: %cladclang %s -I%S/../../include -oCladArray.out 2>&1
// RUN: ./CladArray.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

int main() {
  clad::array<int> test_arr(3);
  clad::array<int> clad_arr(3);
  clad::array<double> double_test_arr(3);
  int arr[] = {2, 2, 2};
  clad::array_ref<int> arr_ref(arr, 3);

  for (int i = 0; i < 3; i++) {
    test_arr[i] = 0;
    clad_arr[i] = i + 1;
    double_test_arr[i] = 0;
  }

  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 0
  //CHECK-EXEC: 1 : 0
  //CHECK-EXEC: 2 : 0

  test_arr = clad_arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr += clad_arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 2
  //CHECK-EXEC: 1 : 4
  //CHECK-EXEC: 2 : 6

  test_arr -= clad_arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr *= clad_arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 4
  //CHECK-EXEC: 2 : 9

  test_arr /= clad_arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr += arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 3
  //CHECK-EXEC: 1 : 4
  //CHECK-EXEC: 2 : 5

  test_arr -= arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr *= arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 2
  //CHECK-EXEC: 1 : 4
  //CHECK-EXEC: 2 : 6

  test_arr /= arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr = arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 2
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 2

  test_arr = clad_arr;

  test_arr += arr_ref;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 3
  //CHECK-EXEC: 1 : 4
  //CHECK-EXEC: 2 : 5

  // clad::array<int> --> clad::array<long double>
  clad::array<long double> type_conv_arr = clad_arr;

  for (int i = 0; i < 3; i++) {
    printf("%d : %.2Lf\n", i, type_conv_arr[i]);
  }
  //CHECK-EXEC: 0 : 1.00
  //CHECK-EXEC: 1 : 2.00
  //CHECK-EXEC: 2 : 3.00

  test_arr -= arr_ref;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr *= arr_ref;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 2
  //CHECK-EXEC: 1 : 4
  //CHECK-EXEC: 2 : 6

  test_arr /= arr_ref;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 1
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 3

  test_arr = arr_ref;
  for (int i = 0; i < 3; i++) {
    printf("%d : %d\n", i, test_arr[i]);
  }
  //CHECK-EXEC: 0 : 2
  //CHECK-EXEC: 1 : 2
  //CHECK-EXEC: 2 : 2

  double_test_arr += 0;
  for (int i = 0; i < 3; i++) {
    printf("%d : %.2f\n", i, double_test_arr[i]);
  }
  //CHECK-EXEC: 0 : 0.00
  //CHECK-EXEC: 1 : 0.00
  //CHECK-EXEC: 2 : 0.00

  double_test_arr += test_arr;
  for (int i = 0; i < 3; i++) {
    printf("%d : %.2f\n", i, double_test_arr[i]);
  }
  // CHECK-EXEC: 0 : 2.00
  // CHECK-EXEC: 1 : 2.00
  // CHECK-EXEC: 2 : 2.00

  clad::array<double> double_test_arr2 = clad::one_hot_vector<double> (3, 1);
  for (int i = 0; i < 3; i++) {
    printf("%d : %.2f\n", i, double_test_arr2[i]);
  }
  // CHECK-EXEC: 0 : 0.00
  // CHECK-EXEC: 1 : 1.00
  // CHECK-EXEC: 2 : 0.00

  // Create a slice of double_test_arr2 and modify one of its elements.
  // This should not modify the original array.
  clad::array<double> double_test_arr2_slice = double_test_arr2.slice(1, 2);
  double_test_arr2_slice[0] = 2;
  for (int i = 0; i < 3; i++) {
    printf("%d : %.2f\n", i, double_test_arr2[i]);
  }
  // CHECK-EXEC: 0 : 0.00
  // CHECK-EXEC: 1 : 1.00
  // CHECK-EXEC: 2 : 0.00

  // Create a slice by creating array_ref and modify one of its elements.
  // This should modify the original array.
  clad::array_ref<double> ref_slice = clad::array_ref<double>(double_test_arr2).slice(1, 2);
  ref_slice[0] = 2;
  for (int i = 0; i < 3; i++) {
    printf("%d : %.2f\n", i, double_test_arr2[i]);
  }
  // CHECK-EXEC: 0 : 0.00
  // CHECK-EXEC: 1 : 2.00
  // CHECK-EXEC: 2 : 0.00

  // Create a clad array from pointer and modify one of its elements.
  // This should not modify the original array.
  double double_test_arr3[] = {1, 2, 3};
  clad::array<double> double_test_arr4(double_test_arr3, 3);
  double_test_arr4[0] = 2;
  for (int i = 0; i < 3; i++) {
    printf("%d : %.2f\n", i, double_test_arr3[i]);
  }
  // CHECK-EXEC: 0 : 1.00
  // CHECK-EXEC: 1 : 2.00
  // CHECK-EXEC: 2 : 3.00

  // An array_ref made from a C-style array keeps the array's size, while one
  // made from a pointer still refers to a single element.
  clad::array_ref<double> c_arr_ref(double_test_arr3);
  clad::array_ref<double> c_arr_ref_copy = double_test_arr3;
  clad::array_ref<const double> const_c_arr_ref(double_test_arr3);
  clad::array_ref<double> ptr_ref(&double_test_arr3[0]);
  printf("%zu %zu %zu %zu\n", c_arr_ref.size(), c_arr_ref_copy.size(),
         const_c_arr_ref.size(), ptr_ref.size());
  // CHECK-EXEC: 3 3 3 1
  c_arr_ref[2] = 4;
  printf("%.2f\n", double_test_arr3[2]);
  // CHECK-EXEC: 4.00

  // Copying an array_ref, and converting it to one of const elements, keep
  // its size.
  clad::array_ref<double> ref_copy(c_arr_ref);
  clad::array_ref<double> ref_copy_init = c_arr_ref;
  clad::array_ref<const double> ref_to_const = c_arr_ref;
  clad::array_ref<const double> ref_to_const_direct(c_arr_ref);
  printf("%zu %zu %zu %zu\n", ref_copy.size(), ref_copy_init.size(),
         ref_to_const.size(), ref_to_const_direct.size());
  // CHECK-EXEC: 3 3 3 3
  // Dropping const, or changing the element type, is still refused.
  static_assert(!std::is_constructible<clad::array_ref<double>,
                                       clad::array_ref<const double>>::value,
                "");
  static_assert(!std::is_constructible<clad::array_ref<int>,
                                       clad::array_ref<double>>::value,
                "");
  printf("%.2f\n", ref_to_const[2]);
  // CHECK-EXEC: 4.00

  // A null pointer constant still makes an empty array_ref of size 1.
  clad::array_ref<double> null_ref(0);
  clad::array_ref<double> nullptr_ref(nullptr);
  printf("%d %zu %d %zu\n", null_ref.ptr() == nullptr, null_ref.size(),
         nullptr_ref.ptr() == nullptr, nullptr_ref.size());
  // CHECK-EXEC: 1 1 1 1
}
