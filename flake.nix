# flake.nix
# askfiles — ask a question, get the sentence from your own files that answers it.
# `nix run github:IceCubeMaker/askfiles`.
{
  description = "askfiles — offline semantic file search: ask a question, get the answering sentence";

  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;

      mkPackage =
        pkgs:
        let
          inherit (pkgs) lib;
          py = pkgs.python3Packages;
          # whisper.cpp's small English model, so transcription works with no
          # runtime download. Exposed as WHISPER_MODEL, the config default.
          whisperModel = pkgs.fetchurl {
            url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin";
            hash = "sha256-oDd5yG3zMjB19eeWyyzlAp8A7Ihp7uP9+4l6/jbG0AI=";
          };
        in
        py.buildPythonApplication {
          pname = "askfiles";
          version = "0.1.0";
          pyproject = true;

          src = self;

          nativeBuildInputs = [
            py.setuptools
            pkgs.makeWrapper
          ];

          propagatedBuildInputs = [
            py.textual
            py.tomli-w
            py.numpy
            py.trafilatura
          ];

          # PDFs use pdftotext (poppler-utils), office/e-book containers use
          # pandoc, and the opt-in enrichment layer uses tesseract (image OCR)
          # and whisper-cli (speech to text).
          #
          # The Laya decision model is NOT bundled: it lives in a separate
          # multi-GB torch/CUDA closure (`laya-worker`) that the system module
          # adds only when you enable it. Retrieval itself is BM25 + cosine.
          postFixup = ''
            wrapProgram $out/bin/askfiles \
              --prefix PATH : ${
                lib.makeBinPath [
                  pkgs.poppler-utils
                  pkgs.pandoc
                  pkgs.tesseract
                  pkgs.whisper-cpp
                ]
              } \
              --set WHISPER_MODEL ${whisperModel}
          '';

          doCheck = true;
          checkPhase = ''
            runHook preCheck
            ${pkgs.python3.interpreter} -m unittest discover -s tests
            runHook postCheck
          '';

          meta = {
            description = "Offline semantic file search: ask a question, get the answering sentence";
            mainProgram = "askfiles";
            license = lib.licenses.mit;
            platforms = lib.platforms.linux;
          };
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          pkg = mkPackage nixpkgs.legacyPackages.${system};
        in
        {
          default = pkg;
          askfiles = pkg;
        }
      );

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/askfiles";
        };
      });

      checks = forAllSystems (system: {
        default = self.packages.${system}.default;
      });

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          py = pkgs.python3Packages;
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.python3
              py.textual
              py.tomli-w
              py.numpy
              py.trafilatura
              pkgs.poppler-utils
              pkgs.pandoc
              pkgs.tesseract
              pkgs.whisper-cpp
            ];
          };
        }
      );

      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt-rfc-style);
    };
}
