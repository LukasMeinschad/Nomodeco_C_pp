#pragma once 

// Finite-difference derivatives
//   Forward:   (f(x+h) - f(x)) / h                                error O(h)
//   Central:   (f(x+h) - f(x-h)) / 2h                             error O(h^2)
//   Central4:  (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / 12h     error O(h^4)


#include <functional>
#include <stdexcept>

namespace nomodeco {

class FiniteDifference {
public:
    // Enum gives choices which scheme to use
   enum class Scheme { Forward, Central, Central4 };

   // Constructor -> : is the member initializer list
   FiniteDifference(Scheme scheme = Scheme::Central, double h = 1e-6) : scheme_(scheme), h_(h) {}

   // pass the function by reference, and works on any function that takes a double, returns a double
   // const at the end just means that the function does not modify the state of the object
   double derivative(const std::function<double(double)>& f, double x) const {
       const double h = h_;
       switch (scheme_) {
            case Scheme::Forward:
                return (f(x + h) - f(x)) / h;
            case Scheme::Central:
                return (f(x + h) - f(x - h)) / (2 * h);
            case Scheme::Central4:
                return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h);
            default:
                throw std::invalid_argument("Invalid finite difference scheme");
       }
       return 0.0; // is never reached
   }


private:
    // Both the scheme and step size are stored as private members
    Scheme scheme_;
    double h_;
};

} // namespace nomodeco