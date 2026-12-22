# Some Notes about the Special C++ Code

+ `static` within a namespace is used to indicate here that the given function is only visible within the given file and cannot be used outside of it. I use this here to limit the scope of the function to the file in which it is defined, which helps to avoid naming conflicts

+ `?` is a shorthand notation for a conditional operator so can be used instead of a if-else statement.

```cpp
int age = 20;

if (age >= 18) {
    status = "Adult";
} else {
    status = "Minor";

// Alternatively
int age = 20;
status = (age >= 18) ? "Adult" : "Minor";
}
``` 

+ `#pragma once` is a preprocessor directive in C++ which ensures that a header file is included only once during a single compilation. This helps to prevent issues related to multiple inclusions of the same header file, such as redefinition errors.


+ `using` keyword inc ++ simplifies the access to namespace members, creates type aliases and makes base-class members available in derived classes.

```cpp
// this is used the following way
// using namespace namespace_name;

using namespace std; // allows you to use standard library names without the std:: prefix
```

```cpp
using namespace std;

// Create a type alias
using LongInt = long long; // LongInt can now be used as an alias for long long

int main() { 
    LongInt cout = 1234567890123456789; // Using the alias LongInt
    cout << "Value: " << cout << endl; // Using std::cout without the std:: prefix
    return 0;
}
```
+ The `std::string_view` class is more light-weight than the `std::string` class

Typicall problem of the string class:

```cpp 
#include <iostream>
#include <string>
using namespace std;

int main() {
    char str_1[]{"Hello !!, GeeksforGeeks"};

    string str_2{ str_1 }; // Copying the string into str_2
    string str_3{ str_2 }; // Copying the string into str_3

    cout << str_1 << '\n';
        <<  str_2 << '\n';
        << str_3 << '\n';
    return 0;
}
```

This has overhead in the memory, both for `str_1` and `str_2` and `str_3` because each string is copied into a new memory location, by static memory allocation. This can be avoided by using `std::string_view`, this provides essentialy a view into the string without copying it, which can save memory and improve performance, especially when dealing with large strings or when passing strings to functions.

```cpp
#include <iostream>
using namespace std;
#include <string_view>

// Driver code
int main()
{
    // View the text "hello", which is
    // stored in the binary
    string_view str_1{ "Hello !!, GeeksforGeeks" };

    // View of the same "hello"
    string_view str_2{ str_1 };

    // View of the same "hello"
    string_view str_3{ str_2 };

    std::cout << str_1 << '\n' << str_2 << '\n' << str_3 << '\n';
    return 0;
}
```

+ `vector.emplace_back()` construct an element in-place at the end of a vector, avoiding unnecessary copies of moves. This means that the element is created directly in the memory allocated for the vector. This leads to improved performance


A efficient way to pass command-line arguments into a `main()` function is via





# Some Notes about Special Python Code

Einstein Summation omits the $(\Sigma)$ symbol whenever an index appears twice in a single term. Core rules are:

+ When a variable appears twice in a single product term, you automatically sum over all possible values
+ A repeated index that gets summed over is a **dummy index**.

Some common examples:

+ Dot Product $\sum_{i=1}^n a_i b_i \to a_ib_i \lor a^i b_i$ (where $i$ is a dummy index)
+ Matrix-vector product $y_i = \sum_{j=1}^n A_{ij} x_j \to y_i = A_{ij} x_j$ (where $j$ is a dummy index)
+ Matrix multiplication $C_{ik} = \sum_{j=1}^n A_{ij} B_{jk} \to C_{ik} = A_{ij} B_{jk}$ (where $j$ is a dummy index)
+ Matrix trace $\sum_{i=1}^n A_{ii} \to A_{ii}$ (where $i$ is a dummy index)
+ Divergence of a vector field $\nabla \cdot \mathbf{F} = \sum_{i=1}^n \frac{\partial F_i}{\partial x_i} \to \frac{\partial F_i}{\partial x_i}$ (where $i$ is a dummy index)

In `numpy`, the `einsum` function can be used to perform this operations efficiently:

```python
import numpy as np
np.einsum('inputs -> outputs', array1, array2)
```

Lets take $v$ and $w$ as 1D vectors and $A$ and $B$ are 2D matrices. Some common operations are:

**Transpose**

```python
np.einsum('ij -> ji', A)  # Transpose of matrix A
```

**Sum all elements**

```python
np.einsum('ij ->', A)  # Sum of all elements in matrix A
```

**Column and Row Sums**

```python
np.einsum('ij -> i', A)  # Sum of each row in matrix A
np.einsum('ij -> j', A)  # Sum of each column in matrix A
```
**Dot Product*

```python
np.einsum('i,i->', v, w)  # Dot product of vectors
```

**Outer product**

```python
np.einsum('i,j->ij', v, w)  # Outer product of vectors
```

**Matrix Multiplication**

```python
np.einsum('ik,kj->ij', A, B)  # Matrix multiplication of A and B
```

## Numba Specialities

The decorates `@njit` compiles a python function into machine code without Python interpreter overhead

+ `cache=True` allows the compiled function to be stored (typically inside `__pycache__` folder) so that it can be reused in future runs without recompilation, which can save time if the function is called multiple times.

+ `inline=True`instruct numba to inline the function at the IR level, this can improve performance by eliminating function call overhead, especially for small functions that are called frequently.


# JSON File format 

Is plain-text file formatted in JavaScript Object Notation.
Data is build from objects ({}-key value pairs) and arrays [] ordered lists which can be nested

```json
{
  "firstName": "Hannah",
  "isActive": true,
  "age": 29,
  "address": {
    "city": "Innsbruck",
    "country": "Austria"
  },
  "tags": ["developer", "hiking"],
  "middleName": null
}
```

Some supported types and strict rules:

+ String uses double quotes
+ Number with decimal notation only
+ Boolean with `true, false`
+ Null `null` representing an empty/absent value
+ Object like `{ "key": "value" }` again using double-quoted string
+ Array `[1,2,3]`with comma separated values


## Python JSON Module

If one has a JSON string, this can be parsed in using `json.load()`.
An example of this is:

```python
import json

# example JSON:
x =  '{ "name":"John", "age":30, "city":"New York"}'

# parse x:
y = json.loads(x)

# the result is a Python dictionary:
print(y["age"])
```

With this given module Python can also be really easily converted into a JSON string
using the `json.dumps()` command

```python
import json

# a Python object
x = {
  "name": "John",
  "age": 30,
  "city": "New York"
}

# convert into JSON:
y = json.dumps(x)

# the result is a JSON string:
print(y)
``` 

## Python functools

Another decorator i use quite heavily in python is the  `functools.lru_cache` 
which memoizes a function's return values using a **Least Recently Used** (LRU) eviction policy.

Basically a repeat call with the same arugments returns the stored result instead of running the function again

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

fib(100)            # instant; without the cache it would never finish
fib.cache_info()    # CacheInfo(hits=98, misses=101, maxsize=128, currsize=101)
```

+ In this example the arguments are combined in a hashable key
+ If the key is in the dictionary (a hit), the stored result is returned and the entry is marked as most recently used
+ If i isn't in the dictorny the function runs and the result is stored. If the cache is already full, the least recently used entry is dropped this stayes effectively $O(1)$





