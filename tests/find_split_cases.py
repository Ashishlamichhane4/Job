
from fractions import Fraction
import math

found = []

for n in range(2, 1001):
    for numerator in range(1, 100):
        fraction_text = f"0.{numerator:02d}"

        float_result = math.floor(n * float(fraction_text))
        exact_result = math.floor(n * Fraction(fraction_text))

        if float_result != exact_result:
            found.append(
                (n, fraction_text, float_result, exact_result)
            )

            if len(found) == 20:
                break

    if len(found) == 20:
        break

for case in found:
    print(case)
