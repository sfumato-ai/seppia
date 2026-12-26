{
  lib,
  cudaPackages,
  cmake,
  ninja,
  autoAddDriverRunpath,
  makeWrapper,
  callPackage,
  version,
  cudaArchitectures ? [ "86" "89" "120" ],
}:

cudaPackages.backendStdenv.mkDerivation {
  pname = "seppia";
  inherit version;

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../CMakeLists.txt
      ../cmake
      ../include
      ../src
      ../third_party
      ../web
      ../LICENSE
      ../THIRD_PARTY_NOTICES.txt
    ];
  };

  nativeBuildInputs = [
    cmake
    ninja
    cudaPackages.cuda_nvcc
    autoAddDriverRunpath
    makeWrapper
  ];

  buildInputs = with cudaPackages; [
    cccl
    cuda_cudart
    libcublas
  ];

  cmakeFlags = [
    # Keep the SDK CMake export relocatable (including cmake --install --prefix).
    (lib.cmakeFeature "CMAKE_INSTALL_INCLUDEDIR" "include")
    (lib.cmakeFeature "CMAKE_INSTALL_LIBDIR" "lib")
    (lib.cmakeFeature "CMAKE_INSTALL_BINDIR" "bin")
    (lib.cmakeBool "SEPPIA_ENABLE_CUDA" true)
    (lib.cmakeBool "SEPPIA_BUILD_CLI" true)
    (lib.cmakeBool "SEPPIA_BUILD_TESTS" false)
    (lib.cmakeBool "CMAKE_INSTALL_RPATH_USE_LINK_PATH" true)
    (lib.cmakeFeature "CMAKE_CUDA_ARCHITECTURES" (lib.concatStringsSep ";" cudaArchitectures))
  ];

  postFixup = callPackage ./runtime.nix { };

  meta = {
    description = "Bare-metal C++20/CUDA LLM inference engine";
    homepage = "https://github.com/sfumato-ai/seppia";
    license = lib.licenses.unfree;
    mainProgram = "seppia";
    platforms = [ "x86_64-linux" ];
  };
}
