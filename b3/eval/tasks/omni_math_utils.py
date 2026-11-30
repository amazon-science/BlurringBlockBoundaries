# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from b3.eval.tasks.utils import math_verify_correct


def process_results_omni_math(doc, results):
    return {"exact_match": 1.0 if math_verify_correct(results[0], str(doc["answer"])) else 0.0}
