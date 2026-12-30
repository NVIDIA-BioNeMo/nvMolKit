#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Replace the packaged RDKit in the conda base environment with a source build
# whose Python bindings use nanobind. Run after every other conda install.
#
# Usage: install_rdkit_nanobind.sh <rdkit_version> <stage_dir>
#   stage_dir holds the built files, so a cached copy skips the build.

set -eo pipefail

RDKIT_VERSION="${1:?RDKit version, for example 2026.9.3}"
STAGE_DIR="${2:?Directory for the staged RDKit install}"
NANOBIND_VERSION="2.15.0"

IFS=. read -r YEAR MONTH PATCH <<< "${RDKIT_VERSION}"
RDKIT_TAG="Release_${YEAR}_$(printf '%02d' "$((10#${MONTH}))")_${PATCH}"

# shellcheck source=/dev/null
. /usr/local/anaconda/etc/profile.d/conda.sh
conda activate base
set -u

python -m pip install "nanobind==${NANOBIND_VERSION}"

if [ ! -f "${STAGE_DIR}/complete" ]; then
    SOURCE_DIR="$(mktemp -d)"
    git clone --quiet --depth 1 --branch "${RDKIT_TAG}" https://github.com/rdkit/rdkit.git "${SOURCE_DIR}"
    cmake -S "${SOURCE_DIR}" -B "${SOURCE_DIR}/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${CONDA_PREFIX}" \
        -DCMAKE_PREFIX_PATH="${CONDA_PREFIX}" \
        -DPython_EXECUTABLE="${CONDA_PREFIX}/bin/python" \
        -DRDK_BUILD_PYTHON_WRAPPERS=ON \
        -DRDK_BUILD_NANOBIND_WRAPPERS=ON \
        -DRDK_BUILD_BOOST_PYTHON_WRAPPERS=OFF \
        -DRDK_INSTALL_INTREE=OFF \
        -DRDK_INSTALL_STATIC_LIBS=OFF \
        -DRDK_BUILD_CPP_TESTS=OFF \
        -DRDK_BUILD_INCHI_SUPPORT=OFF \
        -DRDK_BUILD_AVALON_SUPPORT=OFF \
        -DRDK_BUILD_YAEHMOP_SUPPORT=OFF \
        -DRDK_BUILD_FREESASA_SUPPORT=OFF \
        -DRDK_BUILD_COORDGEN_SUPPORT=OFF \
        -DRDK_BUILD_MAEPARSER_SUPPORT=OFF \
        -DRDK_BUILD_CHEMDRAW_SUPPORT=OFF \
        -DRDK_BUILD_CAIRO_SUPPORT=OFF \
        -DRDK_USE_BOOST_SERIALIZATION=ON
    cmake --build "${SOURCE_DIR}/build" -j "$(nproc)"
    rm -rf "${STAGE_DIR}"
    DESTDIR="${STAGE_DIR}/root" cmake --install "${SOURCE_DIR}/build"
    touch "${STAGE_DIR}/complete"
    rm -rf "${SOURCE_DIR}"
fi

# Leaves the packaged RDKit's dependencies, such as Boost, in place.
conda remove -y --force rdkit librdkit librdkit-dev
cp -a "${STAGE_DIR}/root/." /

cd /tmp
python -c "from rdkit import rdBase; print('RDKit', rdBase.rdkitVersion, rdBase._wrapperType); assert rdBase._wrapperType == 'nanobind'"
