#!/bin/bash
[ -d "$HOME/.dotnet" ] && export DOTNET_ROOT=$HOME/.dotnet PATH=$HOME/.dotnet:$PATH
cd "$(dirname "$0")" && dotnet build Glimmer.slnx -c Release -v q -nologo 2>&1 | grep -E "error|Erreur" | sort -u | cut -c1-300
