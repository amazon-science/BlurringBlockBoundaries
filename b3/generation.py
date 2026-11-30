# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    num_tokens: int
    num_nfe: int
    elapsed_seconds: float
