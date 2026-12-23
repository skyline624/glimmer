#!/bin/bash
# Lance le moteur sur GPU0 sous le verrou commun des cartes, avec un délai maximal (GLIMMER_TIMEOUT secondes).
[ -d "$HOME/.dotnet" ] && export DOTNET_ROOT=$HOME/.dotnet PATH=$HOME/.dotnet:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GLIMMER_GPU:-0}
cd "$(dirname "$0")" && exec flock /tmp/flash-gpu.lock timeout "${GLIMMER_TIMEOUT:-600}" dotnet src/Glimmer.Cli/bin/Release/net10.0/Glimmer.Cli.dll "$@"
