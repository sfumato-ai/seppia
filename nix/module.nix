self:
{ config, lib, pkgs, ... }:

let
  cfg = config.services.seppia;
  inherit (lib) mkEnableOption mkOption mkIf types;
  args = [ "serve" ] ++ lib.optional (cfg.model != null) cfg.model ++ [
    "--host" cfg.host
    "--port" (toString cfg.port)
    "--device" (toString cfg.device)
  ] ++ lib.optionals (cfg.contextSize != null) [ "--ctx" (toString cfg.contextSize) ]
    ++ cfg.extraArgs;
  credentialArgs = lib.optionalString (cfg.apiKeyFile != null) " --api-key-file \"$CREDENTIALS_DIRECTORY/api-key\""
    + lib.optionalString (cfg.adminApiKeyFile != null) " --admin-api-key-file \"$CREDENTIALS_DIRECTORY/admin-api-key\"";
  command = pkgs.writeShellScript "seppia-serve" ''
    exec ${lib.getExe cfg.package} ${lib.escapeShellArgs args}${credentialArgs}
  '';
  credentialOption = name: mkOption {
    type = types.nullOr (types.strMatching "/.+");
    default = null;
    example = "/run/secrets/seppia-${name}";
    description = "Absolute path to a runtime key file (never a Nix store path). Passed using systemd LoadCredential.";
  };
  isRuntimePath = path: path == null || (
    !builtins.hasContext path && !lib.hasPrefix "${builtins.storeDir}/" path
    && !lib.hasInfix "\n" path && !lib.hasInfix "\r" path
  );
  escapeSpecifier = lib.replaceStrings [ "%" ] [ "%%" ];
in {
  options.services.seppia = {
    enable = mkEnableOption "the Seppia CUDA inference server";

    package = mkOption {
      type = types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      defaultText = lib.literalExpression "seppia.packages.x86_64-linux.default";
      description = "Seppia source or prebuilt package.";
    };
    model = mkOption {
      type = types.nullOr types.str;
      default = null;
      example = "/data/models/Qwen4-35B-A3B";
      description = "Model path, local store name or Hugging Face model ID. Use a runtime string, not a Nix path.";
    };
    host = mkOption {
      type = types.str;
      default = "127.0.0.1";
      description = "HTTP listen address.";
    };
    port = mkOption {
      type = types.ints.between 1 65535;
      default = 8003;
      description = "HTTP listen port.";
    };
    device = mkOption {
      type = types.ints.unsigned;
      default = 0;
      description = "CUDA device index.";
    };
    contextSize = mkOption {
      type = types.nullOr (types.either (types.ints.between 16 2147483647)
        (types.strMatching "auto(:[0-9]+)?"));
      default = null;
      example = 262144;
      description = "Context tokens, auto or auto:CAP. Null preserves Seppia's profile default.";
    };
    extraArgs = mkOption {
      type = types.listOf types.str;
      default = [ ];
      example = [ "--quant" "kv=fp8" "--kv-host-budget" "16gb" ];
      description = "Additional CLI arguments, passed individually without shell evaluation. Do not put secrets here.";
    };
    environment = mkOption {
      type = types.attrsOf types.str;
      default = { };
      description = "Additional non-secret service environment variables.";
    };
    writablePaths = mkOption {
      type = types.listOf (types.strMatching "/.+");
      default = [ ];
      example = [ "/data/services/seppia/cache" ];
      description = "Additional existing writable runtime paths (for example, external KV cache directories).";
    };
    apiKeyFile = credentialOption "api-key";
    adminApiKeyFile = credentialOption "admin-api-key";
    openFirewall = mkOption {
      type = types.bool;
      default = false;
      description = "Open the configured TCP port in the NixOS firewall.";
    };
  };

  config = mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.model != null && cfg.model != "";
        message = "services.seppia.model must be set when services.seppia.enable is true.";
      }
      {
        assertion = isRuntimePath cfg.apiKeyFile && isRuntimePath cfg.adminApiKeyFile;
        message = "Seppia API key files must be runtime paths outside the Nix store.";
      }
    ];
    warnings = lib.optional (cfg.apiKeyFile == null && !(builtins.elem cfg.host [ "127.0.0.1" "::1" "localhost" ]))
      "Seppia is listening on a non-loopback address without services.seppia.apiKeyFile.";

    users.groups.seppia = { };
    users.users.seppia = {
      isSystemUser = true;
      group = "seppia";
      extraGroups = [ "video" "render" ];
      home = "/var/lib/seppia";
    };

    networking.firewall.allowedTCPPorts = lib.mkIf cfg.openFirewall [ cfg.port ];
    systemd.services.seppia = {
      description = "Seppia inference server";
      wantedBy = [ "multi-user.target" ];
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      environment = {
        HOME = "/var/lib/seppia";
        XDG_CACHE_HOME = "/var/cache/seppia";
        HF_HOME = "/var/cache/seppia/huggingface";
        SEPPIA_QCACHE_DIR = "/var/cache/seppia/qcache";
      } // cfg.environment;
      serviceConfig = {
        ExecStart = "${command}";
        User = "seppia";
        Group = "seppia";
        StateDirectory = "seppia";
        StateDirectoryMode = "0750";
        CacheDirectory = "seppia";
        CacheDirectoryMode = "0750";
        WorkingDirectory = "/var/lib/seppia";
        UMask = "0077";
        LimitMEMLOCK = "infinity";
        Restart = "on-failure";
        RestartSec = "5s";
        NoNewPrivileges = true;
        ProtectSystem = "strict";
        ReadWritePaths = map (path: escapeSpecifier (builtins.toJSON path)) cfg.writablePaths;
        LoadCredential =
          lib.optional (cfg.apiKeyFile != null) "api-key:${escapeSpecifier cfg.apiKeyFile}"
          ++ lib.optional (cfg.adminApiKeyFile != null) "admin-api-key:${escapeSpecifier cfg.adminApiKeyFile}";
      };
    };
  };
}
