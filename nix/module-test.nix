{ pkgs, nixpkgs, system, module }:

let
  model = "/data/model with spaces; $(touch unexpected)";
  modelArg = "/data/drafter 'quoted'; $(touch unexpected)";
  fake = pkgs.writeShellScriptBin "seppia" ''
    printf '%s\0' "$@" > "$OUTPUT"
  '';
  evaluate = settings: (nixpkgs.lib.nixosSystem {
    inherit system;
    modules = [
      module
      {
        system.stateVersion = "26.11";
        services.seppia = { package = fake; } // settings;
      }
    ];
  }).config;
  disabled = evaluate { };
  missingModel = evaluate { enable = true; };
  storeKey = evaluate {
    enable = true;
    inherit model;
    apiKeyFile = "/nix/store/unsafe-secret";
  };
  invalidPort = builtins.tryEval (evaluate { port = 65536; }).services.seppia.port;
  enabled = evaluate {
    enable = true;
    inherit model;
    port = 18080;
    device = 1;
    contextSize = 262144;
    apiKeyFile = "/run/secrets/seppia key";
    adminApiKeyFile = "/run/secrets/seppia admin";
    extraArgs = [ "--drafter-path" modelArg "--quant" "kv=fp8" ];
    writablePaths = [ "/data/cache with space" "/data/cache%literal" ];
    environment.TEST_FLAG = "present";
  };
  exposed = evaluate {
    enable = true;
    inherit model;
    port = 18081;
    openFirewall = true;
  };
  service = enabled.systemd.services.seppia;
  unit = service.serviceConfig;
in
assert !(disabled.systemd.services ? seppia);
assert !(disabled.users.users ? seppia);
assert builtins.any (a: !a.assertion && a.message ==
  "services.seppia.model must be set when services.seppia.enable is true.") missingModel.assertions;
assert builtins.any (a: !a.assertion && a.message ==
  "Seppia API key files must be runtime paths outside the Nix store.") storeKey.assertions;
assert !invalidPort.success;
assert !(builtins.elem 18080 enabled.networking.firewall.allowedTCPPorts);
assert builtins.elem 18081 exposed.networking.firewall.allowedTCPPorts;
assert unit.User == "seppia" && unit.Group == "seppia";
assert unit.StateDirectory == "seppia" && unit.CacheDirectory == "seppia";
assert unit.LimitMEMLOCK == "infinity";
assert unit.ReadWritePaths == [ "\"/data/cache with space\"" "\"/data/cache%%literal\"" ];
assert pkgs.lib.hasInfix "ReadWritePaths=\"/data/cache with space\"" enabled.systemd.units."seppia.service".text;
assert service.environment.TEST_FLAG == "present";
assert unit.LoadCredential == [ "api-key:/run/secrets/seppia key" "admin-api-key:/run/secrets/seppia admin" ];
assert enabled.users.users.seppia.isSystemUser;
assert enabled.users.users.seppia.extraGroups == [ "video" "render" ];
pkgs.runCommand "seppia-nixos-module-test" { nativeBuildInputs = [ pkgs.python3 ]; } ''
  export CREDENTIALS_DIRECTORY="$TMPDIR/credential directory"
  export OUTPUT="$TMPDIR/argv"
  mkdir -p "$CREDENTIALS_DIRECTORY"
  ${unit.ExecStart}
  test ! -e unexpected
  python3 - <<'PY'
  import os
  from pathlib import Path

  actual = Path(os.environ["OUTPUT"]).read_bytes().split(b"\0")[:-1]
  credentials = os.environ["CREDENTIALS_DIRECTORY"]
  expected = [
      "serve", ${builtins.toJSON model},
      "--host", "127.0.0.1", "--port", "18080", "--device", "1",
      "--ctx", "262144", "--drafter-path", ${builtins.toJSON modelArg},
      "--quant", "kv=fp8",
      "--api-key-file", credentials + "/api-key",
      "--admin-api-key-file", credentials + "/admin-api-key",
  ]
  assert actual == [arg.encode() for arg in expected], actual
  PY
  touch "$out"
''
