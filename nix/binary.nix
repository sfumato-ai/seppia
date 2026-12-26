{
  lib,
  stdenvNoCC,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  autoAddDriverRunpath,
  makeWrapper,
  callPackage,
  variant ? "cu134",
}:

let
  inherit (builtins.fromJSON (builtins.readFile ./release.json)) version hashes;
in
stdenvNoCC.mkDerivation {
  pname = "seppia-bin-${variant}";
  inherit version;

  src = fetchurl {
    url = "https://github.com/sfumato-ai/seppia/releases/download/v${version}/seppia-linux-x86_64-${variant}.tar.gz";
    sha256 = hashes.${variant};
  };

  sourceRoot = ".";
  nativeBuildInputs = [ autoPatchelfHook autoAddDriverRunpath makeWrapper ];
  buildInputs = [ stdenv.cc.cc.lib ];
  dontConfigure = true;
  dontBuild = true;
  # The release is already optimized and stripped by upstream.
  dontStrip = true;

  installPhase = ''
    runHook preInstall
    mkdir -p "$out"
    cp -a bin lib LICENSE THIRD_PARTY_NOTICES.txt "$out/"
    # The official archive omits SDK headers; do not advertise a broken SDK.
    rm -rf "$out/lib/cmake/Seppia"
    runHook postInstall
  '';

  preFixup = ''
    addAutoPatchelfSearchPath "$out/lib"
  '';
  postFixup = callPackage ./runtime.nix { };

  meta = {
    description = "Seppia official prebuilt CUDA ${variant} release";
    homepage = "https://github.com/sfumato-ai/seppia";
    license = lib.licenses.unfree;
    mainProgram = "seppia";
    platforms = [ "x86_64-linux" ];
  };
}
