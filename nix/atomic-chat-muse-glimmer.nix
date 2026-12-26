{ pkgs, flakeRef, curl ? pkgs.curl, hashes ? {
  Q3_K_M = "f0683380ee9dc1b22fcf3d70b9a684ca9561c5fb3e3440a64996e3e09ac20ef3";
  Q4_K_M = "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3";
  Q5_K_M = "5a2784cd68d257d42f2507a78ca6da02e13106ccd9dd054e3f64fc8d730878a1";
} }:

let
  inherit (pkgs) lib;
in pkgs.writeShellApplication {
  name = "atomic-chat-muse-glimmer";
  runtimeInputs = [ curl pkgs.coreutils pkgs.util-linux ];
  text = ''
    readonly flake_ref=${lib.escapeShellArg flakeRef}
    readonly model_repo=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF
    readonly model_revision=e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2
    declare -Ar model_hashes=(
      ${lib.concatStringsSep "\n" (lib.mapAttrsToList
        (quant: hash: "[${lib.escapeShellArg quant}]=${lib.escapeShellArg hash}") hashes)}
    )
    export CURL_CA_BUNDLE="''${CURL_CA_BUNDLE:-${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt}"
  '' + builtins.readFile ./atomic-chat-muse-glimmer.sh;
  meta.description = "Run AtomicChat Muse Glimmer 1.5 30B GGUF using an official Seppia release";
}
