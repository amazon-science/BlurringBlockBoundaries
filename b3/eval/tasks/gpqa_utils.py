# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""GPQA Diamond with the option order derived from the question text, so it is the same in every run."""
import hashlib
import random


def preprocess(text):
    if text is None:
        return " "
    return text.strip().replace(" [title]", ". ").replace("  ", " ")


def process_docs(dataset):
    def _process_doc(doc):
        correct = preprocess(doc["Correct Answer"])
        choices = [preprocess(doc[f"Incorrect Answer {i}"]) for i in (1, 2, 3)] + [correct]
        seed = int.from_bytes(hashlib.sha256(doc["Question"].encode("utf-8")).digest()[:8], "big")
        random.Random(seed).shuffle(choices)
        index = choices.index(correct)
        return {
            "choice1": choices[0],
            "choice2": choices[1],
            "choice3": choices[2],
            "choice4": choices[3],
            "choices": list(choices),
            "answer": f"({chr(65 + index)})",
        }

    return dataset.map(_process_doc)
