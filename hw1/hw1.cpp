#include <iostream>
#include <cmath>
using namespace std;

int main(){
  cout.precision(6);
  float a, b, c;
  cin >> a >> b >> c;
  if (a == 0 && b == 0 && c == 0){
    cout << "any";
  } else if (a == 0 && b == 0){
    cout << "incorrect";
  } else if (a == 0){
    cout << fixed << -c / b;
  } else {
    float x1, x2, dSquare;
    dSquare = b * b - 4 * a * c;
    if (dSquare < 0){
      cout << "imaginary";
    } else if (dSquare == 0){
      cout << fixed << -b / (2 * a);
    } else {
      x1 = (-b + sqrt(dSquare)) / (2 * a);
      x2 = (-b - sqrt(dSquare)) / (2 * a);
      cout << fixed << x1 << " " << x2;
    }
  }
  return 0;
}
