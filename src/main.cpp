#include <iostream>
#include "types.h"

void runMonteCarlo(OptionParams params);

int main() {
    // Define an Asian Call Option
    OptionParams params;
    params.S0 = 100.0f;        // Spot price
    params.K = 100.0f;         // Strike price
    params.T = 1.0f;           // 1 year to maturity
    params.r = 0.05f;          // 5% interest rate
    params.sigma = 0.2f;       // 20% volatility
    params.timeSteps = 252;    // Trading days
    params.numPaths = 1000000; // 1 million simulations

    runMonteCarlo(params);

    return 0;
}