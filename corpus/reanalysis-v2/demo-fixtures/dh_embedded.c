/* Keep a direct call to the embedded Mbed TLS implementation in the demo ELF. */
#include <mbedtls/dhm.h>

int demo_derive(mbedtls_dhm_context *ctx, unsigned char *output,
                size_t size, size_t *length, mbedtls_f_rng_t *rng, void *state)
{
    return mbedtls_dhm_calc_secret(ctx, output, size, length, rng, state);
}
