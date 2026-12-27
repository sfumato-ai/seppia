{ lib, openssl, sqlite, cacert }:

# These libraries are loaded at runtime (not DT_NEEDED). The host, not Nix,
# supplies libcuda and NVML; never use CUDA toolkit driver stubs at runtime.
''
  wrapProgram "$out/bin/seppia" \
    --prefix LD_LIBRARY_PATH : "/run/opengl-driver/lib:${lib.makeLibraryPath [ openssl sqlite ]}" \
    --set-default SSL_CERT_FILE "${cacert}/etc/ssl/certs/ca-bundle.crt"
''
