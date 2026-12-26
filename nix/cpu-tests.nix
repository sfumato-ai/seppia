{
  lib,
  stdenv,
  cmake,
  ninja,
  python3,
  openssl,
  sqlite,
  cacert,
  version,
}:

stdenv.mkDerivation {
  pname = "seppia-cpu-tests";
  inherit version;
  src = lib.cleanSource ../.;
  nativeBuildInputs = [ cmake ninja python3 ];
  cmakeFlags = [
    # Keep the SDK CMake export relocatable (including cmake --install --prefix).
    (lib.cmakeFeature "CMAKE_INSTALL_INCLUDEDIR" "include")
    (lib.cmakeFeature "CMAKE_INSTALL_LIBDIR" "lib")
    (lib.cmakeFeature "CMAKE_INSTALL_BINDIR" "bin")
    (lib.cmakeBool "SEPPIA_ENABLE_CUDA" false)
    (lib.cmakeBool "SEPPIA_BUILD_CLI" false)
    (lib.cmakeBool "SEPPIA_BUILD_TESTS" true)
  ];
  buildFlags = [ "seppia_cpu_tests" ];
  doCheck = true;
  checkPhase = ''
    runHook preCheck
    export HOME="$TMPDIR/home"
    export SEPPIA_TEST_DIRECT_IO_DIR="$NIX_BUILD_TOP"
    mkdir -p "$HOME"
    export LD_LIBRARY_PATH="${lib.makeLibraryPath [ openssl sqlite ]}"
    export SSL_CERT_FILE="${cacert}/etc/ssl/certs/ca-bundle.crt"
    python3 ../scripts/premerge_gate.py --step ctest-mt --build "$PWD" --filter '^serve_http_torture$' --repeat 20
    cp Testing/Temporary/LastTest.log http-torture-LastTest.log
    python3 ../scripts/premerge_gate.py --step ctest-cpu --build "$PWD"
    cp Testing/Temporary/LastTest.log cpu-LastTest.log
    python3 ../scripts/premerge_gate.py --step ctest-mt --build "$PWD" --repeat 5
    python3 ../scripts/check_sdk_install.py --build "$PWD"
    runHook postCheck
  '';
  installPhase = ''
    mkdir -p "$out"
    cp http-torture-LastTest.log "$out/LastTest-http-torture.log"
    cp cpu-LastTest.log "$out/LastTest.log"
    cp Testing/Temporary/LastTest.log "$out/LastTest-mt.log"
  '';
}
