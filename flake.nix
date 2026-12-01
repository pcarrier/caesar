{
  description = "Julia inference for the Qwen3.5-2B checkpoint";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.xmit.url = "github:xmit-dev/xmit";
  inputs.xmit.inputs.nixpkgs.follows = "nixpkgs";

  outputs = { self, nixpkgs, xmit }:
    let
      eachSystem = nixpkgs.lib.genAttrs [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
    in {
      packages = eachSystem (system:
        let pkgs = nixpkgs.legacyPackages.${system};
        in {
          default = pkgs.writeShellScriptBin "caesar" ''
            export PATH="${pkgs.lib.makeBinPath [ pkgs.curl pkgs.ffmpeg-headless ]}:$PATH"
            export JULIA_NUM_THREADS="''${JULIA_NUM_THREADS:-auto}"
            exec ${pkgs.julia-bin}/bin/julia --project=${self} ${self}/bin/caesar "$@"
          '';
        });
      devShells = eachSystem (system:
        let pkgs = nixpkgs.legacyPackages.${system};
        in {
          default = pkgs.mkShellNoCC {
            packages = [ pkgs.julia-bin pkgs.ffmpeg-headless pkgs.curl xmit.packages.${system}.default ];
            shellHook = ''
              export JULIA_PROJECT="$PWD"
              export JULIA_NUM_THREADS="''${JULIA_NUM_THREADS:-auto}"
              export PATH="$PWD/bin:$PATH"
            '';
          };
        });
    };
}
