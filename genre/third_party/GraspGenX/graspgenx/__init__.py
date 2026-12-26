# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Vendored minimal runtime subset for GenRe.
# On-import network / git-clone hooks (`ensure_gripper_descriptions`, `ensure_checkpoints`)
# are intentionally removed so importing `graspgenx` is strictly offline and side-effect-free.

try:
    from graspgenx.utils.logging_config import setup_logging

    setup_logging()
except ImportError:
    pass

__version__ = "0.1.0"
