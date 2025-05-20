#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 21 14:40:51 2018
Modified on Thu Jun 20 11:38:06 2019
Modified on Thu Aug 20 10:40:37 2020
Modified on Fri Sep 10 15:35:08 2021

@author: Omid Sadjadi <omid.sadjadi@nist.gov>
"""

import argparse
import numpy as np
import src.util.sre21_scoring.sre_scorer as sc
import src.util.sre21_scoring.scoring_utils as st
from src.util.sre21_scoring.sre_submission_validator import validate_me


def score_me(system_output_file, trial_key_file,
             configuration, partitions, sub_partition):
    trial_key = st.read_tsv_file(trial_key_file)
    sys_out = st.read_tsv_file(system_output_file, names=['modelid', 'segmentid', 'flag', 'LLR'], delimiter=' ')
    scores = sys_out['LLR']
    tar_nontar_labs = st.compute_numeric_labels(trial_key)
    results = {}
    for track, p_target in configuration.items():
        pmasks = st.compute_partition_masks(trial_key,
                                            partitions,
                                            sub_partition)
        partition_masks, partition_lists = pmasks
        #else:
        #    partition_masks = [dataset_mask[dataset_mask]]

        actc = st.compute_equalized_act_cost(scores, partition_masks,
                                             tar_nontar_labs, p_target)

        res = st.compute_equalized_min_cost(scores,
                                            partition_masks,
                                            tar_nontar_labs, p_target)
        eer, minc = res[:2]
        results[track] = [eer, minc, actc]
    return results


def main():
    parser = argparse.ArgumentParser(description='SRE20 Submission Scorer.')
    parser.add_argument("-o", "--output", help="path to system output file",
                        type=str, required=True)
    parser.add_argument("-l", "--trials", help="path to the list of trials, "
                        "e.g., /path/to/LDC2020E28/doc/sre20_dev_trials.tsv",
                        type=str, required=True)
    parser.add_argument("-r", "--key", help="path to the trial key, e.g., "
                        "/path/to/LDC2020E28/doc/sre20_dev_trial_key.tsv",
                        type=str, required=True)
    parser.add_argument("-t", "--track", help="Evaluation track",
                        type=str, default="audio", required=True,
                        choices=['audio', 'visual', 'audio-visual'])
    allowed_choices = ['male', 'female', '1', '3', 'Y', 'N']
    parser.add_argument("-p", "--subpartition", help="subpartition for which "
                        "the score should be computed, e.g., male. This "
                        "option can only be set for the CMN2",
                        type=str, choices=allowed_choices)
    parser.add_argument("-n", "--lines", help="Number of lines to print",
                        type=int, default=20)

    args = parser.parse_args()
    system_output_file = args.output
    trial_list_file = args.trials
    sub_partition = args.subpartition
    trial_key_file = args.key
    max_lines = args.lines
    track = args.track

    # if validate_me(system_output_file, trial_list_file, track, max_lines=max_lines):
    #     print("System output failed the validation step. Exiting...\n")
    #     return

    # ---- configuration and partitions ----
    # BEGIN
    configuration = {'audio': [0.01, 0.05],
                     'visual': [0.01, 0.05],
                     'audio-visual': [0.01, 0.05]}

    partitions = {'audio':{
                  'num_enroll_segs': [1],
                  'phone_num_match': ['Y', 'N'],
                  'gender': ['male', 'female'],
                  'source_type_match': ['Y', 'N'],
                  'language_match': ['Y', 'N']
                  },
                  'audio-visual':{
                  'num_enroll_segs': [1],
                  'phone_num_match': ['N'],
                  'gender': ['male', 'female'],
                  'source_type_match': ['N'],
                  'language_match': ['Y', 'N']
                  },
                  'visual':{
                  'gender': ['male', 'female']
                  }
                 }
    # END

    track_config = dict(zip([track], [configuration[track]]))
    results = score_me(system_output_file, trial_key_file, track_config,
                       partitions[track], sub_partition)

    print(f'\n{"Track":<20s}{"EER[%]":<10s}{"min_C":<10s}{"act_C":<10s}')
    for track, res in results.items():
        eer, minc, actc = res
        print(f'{track.capitalize():<20}{eer*100:<10.2f}{minc:<10.3f}{actc:<10.3f}')


if __name__ == '__main__':
    main()

