# M4 Pro · measured results

Weights are safetensors on disk, in decimal GB. Build is conversion with calibration, excluding load and save. Peak is generation. PPL uses 2,040 targets per domain.

## Qwen2.5–0.5B

|Mode|Method|Disk GB|Peak GB|tok/s|Build s|WT2|Python|
|---|---|---:|---:|---:|---:|---:|---:|
|—|bf16|0.9881|1.0020|75.36|0.000|22.4503|3.1301|
|mxfp4|mlx_default|0.2626|0.3053|92.69|0.140|36.3170|5.0886|
|mxfp4|sq_fold|0.2626|0.3053|100.69|0.413|128.7783|11.0830|
|mxfp4|bw_cs_diag|0.2626|0.3053|101.16|0.414|220.2334|22.9342|
|mxfp4|bw_fold|0.2626|0.3053|96.97|3.672|37.1483|5.1154|
|mxfp4|sq_weight|0.2626|0.3053|92.70|0.630|37.3380|4.9695|
|mxfp4|cs_weight|0.2626|0.3053|92.98|0.435|36.2763|5.0972|
|nvfp4|mlx_default|0.2780|0.3208|92.89|0.132|30.1327|4.1160|
|nvfp4|sq_fold|0.2780|0.3209|58.29|0.389|973.5160|433.9017|
|nvfp4|bw_cs_diag|0.2780|0.3208|73.10|0.826|98970.2883|448111.4073|
|nvfp4|bw_fold|0.2780|0.3208|71.65|6.587|29.4452|4.2684|
|nvfp4|sq_weight|0.2780|0.3209|96.99|0.351|29.5030|3.8519|
|nvfp4|cs_weight|0.2780|0.3208|97.30|0.351|28.7849|3.8733|
|affine|mlx_default|0.3089|0.3528|81.68|0.349|26.3250|3.7473|
|affine|sq_fold|0.3089|0.3530|97.92|0.435|87.2739|12.5283|
|affine|bw_cs_diag|0.3089|0.3528|88.24|0.701|116.8699|18.3681|
|affine|bw_fold|0.3089|0.3528|99.52|4.273|24.7763|3.5614|
|affine|sq_weight|0.3089|0.3530|104.46|0.340|25.2384|3.5935|
|affine|cs_weight|0.3089|0.3528|100.36|0.385|24.9375|3.5040|

### Greedy completions · first 48 tokens or stop

Prompt:

~~~
The three main differences between a river and a lake are
~~~

**dense / bf16**

~~~
 ____ ① the water level of a river is higher than that of a lake ② the water level of a river is lower than that of a lake ③ the water volume of a river is larger than that of a
~~~

**mxfp4 / mlx_default**

~~~
 the water depth, the water surface area, and the water surface area. Which of the following statements about the three differences are correct? 
A. The water depth in a river is greater than in a lake. 
B. The water
~~~

**mxfp4 / sq_fold**

~~~
 the three main differences between a river and a lake are the three main differences between a river and a lake are the three main differences between a river and a lake are the three main differences between a river and a lake are the three main differences
~~~

**mxfp4 / bw_cs_diag**

~~~
 the same. A. B. C. D. E. F. G. H. I. B. C. D. E F G H I B C D E F G H I B C D E F G H I
~~~

**mxfp4 / bw_fold**

~~~
 the shape of the bodies of water and the depth of the water. The shape of the bodies of water is the difference between the river and the lake. The shape of the bodies of water is the difference between the river and the lake.
~~~

**mxfp4 / sq_weight**

~~~

A. the water level
B. the water temperature
C. the water flow
D. the water area
Answer:
A

Which of the following statements about the relationship between the three major rivers in the figure is incorrect?

~~~

**mxfp4 / cs_weight**

~~~
 the amount of water, the amount of surface area, and the amount of surface area. The amount of surface area refers to the area of the surface. The amount of surface area refers to the area of the surface. The amount of surface
~~~

**nvfp4 / mlx_default**

~~~
 ____ ① the former has a large volume, while the latter has a small volume. ② the former has a large width, while the latter has a small width. ③ the former has a large depth, while
~~~

**nvfp4 / sq_fold**

~~~
 a river is a a a a a a a a a a a a a a a a a a a b b b b b b b b b b b b b b b b b b b b b b b b b b
~~~

**nvfp4 / bw_cs_diag**

~~~
 a_ a_____台台台台值得值得值得值得 Dabei值得
~~~

**nvfp4 / bw_fold**

~~~
 ____ ① river water is clear and transparent, while lake water is turbid ② river water is rich in nutrients, while lake water is rich in oxygen ③ river water is rich in oxygen, while lake water is
~~~

**nvfp4 / sq_weight**

~~~
: ____
A. Water volume
B. Water depth
C. Water temperature
D. Water quality
Answer:
ABC

The main types of riverbed erosion in China include: ____
A. Erosion by flowing water
~~~

**nvfp4 / cs_weight**

~~~
 that rivers have ________ and lakes have ________.
A. water, water
B. water, water
C. water, water
D. water, water
答案: B

The ________ is the most important part of
~~~

**affine / mlx_default**

~~~
 ____.
A. The water level in a lake is higher than that in a river
B. The water level in a lake is lower than that in a river
C. The water in a lake is fresh and clear
D.
~~~

**affine / sq_fold**

~~~
 the type of water and the amount of water. The type of water is the same for both the river and the lake. The amount of water is the same for both the river and the lake. The difference in the type of water is
~~~

**affine / bw_cs_diag**

~~~
 the following: 1. the width of the river and the width of the lake and the depth of the river and the depth of the lake and the distance of the river and the distance of the lake and the distance of the river and
~~~

**affine / bw_fold**

~~~
 ____.
A. The water level in a river is higher than that in a lake
B. The water level in a river is lower than that in a lake
C. The water in a river is turbid and clear
D
~~~

**affine / sq_weight**

~~~
 ____ ① the water in a lake is fresh water, while that in a river is salt water ② the water in a lake is fresh water, while that in a river is salt water ③ the water in a
~~~

**affine / cs_weight**

~~~
 ____.
A. The water level in a river is higher than in a lake
B. The water level in a river is lower than in a lake
C. The water level in a river is higher than in a river
D
~~~

Prompt:

~~~
def fibonacci(n: int) -> int:
    """Return the nth Fibonacci number."""

~~~

**dense / bf16**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def fibonacci_iterative(n:
~~~

**mxfp4 / mlx_default**

~~~
    assert isinstance(n, int) and n >= 0, "n must be a positive integer"
    a, b = 0, 1
    for i in range(n):
        a, b = b, a +
~~~

**mxfp4 / sq_fold**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    elif n == 2:
        return 1
    elif n == 3:
        return 3

~~~

**mxfp4 / bw_cs_diag**

~~~
    a = 0
    b = 1
    for i in range(n):
        a, b = b, a
    return a

n = 0
print(fibonacci(n))  #   
~~~

**mxfp4 / bw_fold**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)
~~~

**mxfp4 / sq_weight**

~~~
    assert n >= 0, "n must be >= 0"
    assert n >= 0, "n must be >= 0"
    assert n >= 0, "n must be >= 0"
    assert n
~~~

**mxfp4 / cs_weight**

~~~
    a, b = 0, 1
    for _ in range(n - 1):
        a, b = b, a + b
    return a
~~~

**nvfp4 / mlx_default**

~~~
    if n <= 1:
        return n
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)

# Example usage:
print(fibonacci(10))  # Output: 55
~~~

**nvfp4 / sq_fold**

~~~
    "The the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the
~~~

**nvfp4 / bw_cs_diag**

~~~
 � tensor
~~~

**nvfp4 / bw_fold**

~~~
    if n <= 1:
        return n
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)

# print(fibonacci(10))
~~~

**nvfp4 / sq_weight**

~~~
    if n == 0:
        return 0
    if n == 1:
        return 1
    return fibonacci(n - 1) + fibonacci(n - 2)


def fibonacci_sequence(n: int) -> list
~~~

**nvfp4 / cs_weight**

~~~
    if n <= 1:
        return n
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def fibonacci(n: int) -> int:
    """Return the nth Fibonacci number."""
    if
~~~

**affine / mlx_default**

~~~
    if n < 1:
        raise ValueError("n must be greater than 0")
    if n == 1:
        return 0
    if n == 2:
        return 1
    return fibonacci(n-
~~~

**affine / sq_fold**

~~~
    if n == 0 or n == 1:
        return 1
    if n == 2:
        return 1
    if n == 3:
        return 1
    if n == 4:

~~~

**affine / bw_cs_diag**

~~~
    a = 0
    b = a + b
    c = a * b
    d = a * b
    e = a * b
    return a * b * c * d * b * a *
~~~

**affine / bw_fold**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def fibonacci2(n: int
~~~

**affine / sq_weight**

~~~
    if n < 1:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def main() -> None:

~~~

**affine / cs_weight**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def fibonacci(n: int)
~~~

## Qwen2.5–3B

|Mode|Method|Disk GB|Peak GB|tok/s|Build s|WT2|Python|
|---|---|---:|---:|---:|---:|---:|---:|
|—|bf16|6.1719|6.1859|18.27|0.000|13.7141|2.3104|
|mxfp4|mlx_default|1.6398|1.7092|30.91|1.831|17.0414|2.8669|
|mxfp4|sq_fold|1.6398|1.7092|35.31|6.618|16021.9616|40400.8232|
|mxfp4|bw_fold|1.6398|1.7095|39.30|25.190|16.8391|2.8219|
|mxfp4|sq_weight|1.6398|1.7092|41.33|3.794|17.4203|2.8669|
|nvfp4|mlx_default|1.7363|1.8057|41.54|1.870|15.7080|2.5396|
|nvfp4|sq_fold|1.7363|1.8057|44.19|2.647|11598.7835|36975.5467|
|nvfp4|bw_fold|1.7363|1.8067|39.28|23.736|15.8629|2.7087|
|nvfp4|sq_weight|1.7363|1.8057|39.43|3.331|15.7438|2.5287|
|affine|mlx_default|1.9291|1.9986|32.65|1.724|15.7811|2.4879|
|affine|sq_fold|1.9291|1.9986|40.38|3.719|64608.6086|226821.9865|
|affine|bw_fold|1.9291|2.0010|31.59|30.353|15.0649|2.4174|
|affine|sq_weight|1.9291|1.9986|35.82|3.955|15.3071|2.4941|

### Greedy completions · first 48 tokens or stop

Prompt:

~~~
The three main differences between a river and a lake are
~~~

**dense / bf16**

~~~
: 1) a river flows, while a lake is still; 2) a river is usually longer than a lake; 3) a river is usually wider than a lake. Is the above statement correct?
A. Correct

~~~

**mxfp4 / mlx_default**

~~~
:
A. A river has a larger surface area than a lake.
B. A river has a more significant flow rate than a lake.
C. A river has a more significant flow rate than a lake.
D. A river has a
~~~

**mxfp4 / sq_fold**

~~~
  
.
.
。\      
.
.
。\      
.
.
。
.
。\      
.
.
.
.
。\      

 
~~~

**mxfp4 / bw_fold**

~~~
: the river has a larger flow rate, the river has a more significant drop, and the river has a more significant width. Is the following statement true or false?
A. True
True or False?
Answer:
True

The primary
~~~

**mxfp4 / sq_weight**

~~~
 the shape, the size, and the depth. A river is a long and narrow body of water that flows from one place to another. A lake is a large body of water that is not connected to any other body of water. The
~~~

**nvfp4 / mlx_default**

~~~
: 1) a river flows, a lake does not; 2) a river has a source, a lake does not; 3) a river has a mouth, a lake does not. A. Correct B. Incorrect

~~~

**nvfp4 / sq_fold**

~~~
  














































~~~

**nvfp4 / bw_fold**

~~~
 that a river is a natural body of water that flows from one place to another, while a lake is a natural body of water that is not connected to any other body of water. A river is a natural body of water that flows from
~~~

**nvfp4 / sq_weight**

~~~
 that a river is a flowing body of water that is constantly changing, a lake is a still body of water that is not constantly changing, and a river is a body of water that is constantly changing, while a lake is a body of
~~~

**affine / mlx_default**

~~~
 ____.
A. Water source
diverse
size
shape
Answer: ABC

Which of the following are characteristics of a lake?
A. Water source
B. Diverse
C. Size
D. Shape
Answer
~~~

**affine / sq_fold**

~~~
 � -
inati
cctor  a": ai as  as"ss sses s s s sses  a a s ss s s
~~~

**affine / bw_fold**

~~~
: 1) a river is a natural body of water, while a lake is a man-made body of water; 2) a river is a flowing body of water, while a lake is a standing body of water; 3
~~~

**affine / sq_weight**

~~~
: 1) a river is a body of water that flows, while a lake is a body of water that does not flow; 2) a river is usually longer than a lake; 3) a river is usually narrower than
~~~

Prompt:

~~~
def fibonacci(n: int) -> int:
    """Return the nth Fibonacci number."""

~~~

**dense / bf16**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def lucas(n: int
~~~

**mxfp4 / mlx_default**

~~~
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0
    if n == 1:
        return 1
    return fibonacci(n - 1
~~~

**mxfp4 / sq_fold**

~~~
           to  
         to  
       

       

      
~~~

**mxfp4 / bw_fold**

~~~
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0
    if n == 1:
        return 1
    return fibonacci(n - 1
~~~

**mxfp4 / sq_weight**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def lucas(n: int
~~~

**nvfp4 / mlx_default**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def lucas(n: int
~~~

**nvfp4 / sq_fold**

~~~
 “  












































~~~

**nvfp4 / bw_fold**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)
~~~

**nvfp4 / sq_weight**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def lucas(n: int
~~~

**affine / mlx_default**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def main():
    print(f
~~~

**affine / sq_fold**

~~~
及埚  a s  a" " " " " " s s ss s s s s s s s s s s s
~~~

**affine / bw_fold**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n - 1) + fibonacci(n - 2)


def lucas(n: int
~~~

**affine / sq_weight**

~~~
    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)


def lucas(n: int) ->
~~~

