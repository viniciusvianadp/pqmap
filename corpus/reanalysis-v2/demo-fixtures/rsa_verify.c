/* Small linked binary for checking whether the demo finds an RSA call site. */
#define OPENSSL_SUPPRESS_DEPRECATED
#include <openssl/objects.h>
#include <openssl/rsa.h>

int main(void)
{
    unsigned char digest[32] = {0};
    unsigned char signature[256] = {0};
    RSA *key = RSA_new();
    if (key == NULL)
        return 1;
    int verified = RSA_verify(NID_sha256, digest, sizeof(digest),
                              signature, sizeof(signature), key);
    RSA_free(key);
    return verified ? 0 : 1;
}
