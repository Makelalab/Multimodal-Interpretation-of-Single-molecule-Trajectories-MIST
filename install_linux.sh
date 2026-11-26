#!/bin/bash

# Download miniforge installer
if [[ ! -f Miniforge3-Linux-x86_64.sh ]]; then
  wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
fi

# Default installation location
DEFAULT_INSTALL=$PWD/envs

# Set install location
INSTALL_LOCATION=${DEFAULT_INSTALL}/smpp-${GIT_VERSION}

echo "Installing environment to $INSTALL_LOCATION"

# Install miniforge
bash Miniforge3-Linux-x86_64.sh -b -p $INSTALL_LOCATION

# Activate miniforge by changing program search path
export PATH=$PATH:$INSTALL_LOCATION/bin

# Install packages to miniforge environment
conda env update -n base -f environment.yml

echo "To use this environment, run:"
echo ""
echo "export PATH=\$PATH:$INSTALL_LOCATION/bin"
