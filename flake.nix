{
  description = "Seppia CUDA inference engine and NixOS service";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      # The release archives and this CI matrix target Linux x86_64.
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      version = "git-${self.shortRev or "dirty"}";
      source = cudaPackages: pkgs.callPackage ./nix/package.nix {
        inherit cudaPackages version;
      };
      binary = variant: pkgs.callPackage ./nix/binary.nix { inherit variant; };
      cu134 = source pkgs.cudaPackages_13_4;
      cu128 = source pkgs.cudaPackages_12_8;
      bin134 = binary "cu134";
      bin128 = binary "cu128";
      module = import ./nix/module.nix self;
      flakeRef = "path:${self.outPath}";
      atomicChatMuseGlimmer = import ./nix/atomic-chat-muse-glimmer.nix {
        inherit pkgs flakeRef;
      };
      smoke = package: toolkit: expectedVersion: pkgs.callPackage ./nix/smoke.nix {
        inherit package toolkit expectedVersion;
      };
    in {
      packages.${system} = {
        default = cu134;
        seppia = cu134;
        seppia-cu134 = cu134;
        seppia-cu128 = cu128;
        seppia-bin-cu134 = bin134;
        seppia-bin-cu128 = bin128;
        # Single-architecture builds keep CI and local development inexpensive.
        seppia-sm86 = cu134.override { cudaArchitectures = [ "86" ]; };
        seppia-cu128-sm86 = cu128.override { cudaArchitectures = [ "86" ]; };
      };

      apps.${system}.atomic-chat-muse-glimmer = {
        type = "app";
        program = pkgs.lib.getExe atomicChatMuseGlimmer;
      };

      nixosModules = {
        default = module;
        seppia = module;
      };

      devShells.${system}.default = (pkgs.mkShell.override {
        stdenv = pkgs.cudaPackages_13_4.backendStdenv;
      }) {
        inputsFrom = [ cu134 ];
        packages = with pkgs; [ git python3 pkg-config ];
        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [ pkgs.openssl pkgs.sqlite ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };

      checks.${system} = {
        cpu = pkgs.callPackage ./nix/cpu-tests.nix { inherit version; };
        module = import ./nix/module-test.nix { inherit pkgs nixpkgs system module; };
        atomic-chat-muse-glimmer = import ./nix/atomic-chat-muse-glimmer-test.nix {
          inherit pkgs flakeRef;
        };
        binary-cu134 = smoke bin134 "13.4" bin134.version;
        binary-cu128 = smoke bin128 "12.8" bin128.version;
        source-cu134 = smoke self.packages.${system}.seppia-sm86 "13.4" null;
        source-cu128 = smoke self.packages.${system}.seppia-cu128-sm86 "12.8" null;
      };
    };
}
