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