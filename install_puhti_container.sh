#!/bin/bash

# Get environment variables
source config.env

# Get git version name
GIT_VERSION=$(git describe)

# Default installation location
DEFAULT_INSTALL=$PWD/containers

# Set install location
INSTALL_LOCATION=${SMPP_CONTAINER_DIR:=${DEFAULT_INSTALL}}/smpp-${GIT_VERSION}

# Load tykky for containerization
module load tykky

echo "Installing container to $INSTALL_LOCATION"

# Create container
conda-containerize new --prefix $INSTALL_LOCATION environment.yml
