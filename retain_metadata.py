"""Retained bounded response metadata observer; no transport, clock or inference changes."""
import copy
import json
FIELDS = ('spec_accept_rate', 'spec_accept_length', 'spec_cap_length', 'spec_block_accept_length', 'spec_num_correct_drafts', 'spec_num_proposed_drafts', 'spec_verify_ct', 'spec_correct_drafts_histogram', 'spec_cap_lens_histogram')

def retain_spec_details(chunk, output):
    """Preserve the final response-level n=1 extension; never gate model success."""
    extension = chunk.get('sglext')
    if not isinstance(extension, dict) or extension.get('spec_tokens_details') is None:
        return 'ABSENT'
    details = extension['spec_tokens_details']
    if not isinstance(details, dict):
        output.extra_details_data['spec_capture_status'] = 'UNSUPPORTED_NON_N1_DETAILS'
        return 'UNSUPPORTED_NON_N1_DETAILS'
    retained = {key: copy.deepcopy(details[key]) for key in FIELDS if key in details}
    try:
        encoded = json.dumps(retained, allow_nan=False)
    except (TypeError, ValueError):
        output.extra_details_data['spec_capture_status'] = 'INVALID_RESPONSE_METADATA'
        return 'INVALID_RESPONSE_METADATA'
    if len(encoded.encode()) > 8192:
        output.extra_details_data['spec_capture_status'] = 'RESPONSE_METADATA_TOO_LARGE'
        return 'RESPONSE_METADATA_TOO_LARGE'
    previous = output.extra_details_data.get('sglang_spec_tokens_details')
    if previous is not None and previous != retained:
        output.extra_details_data['spec_capture_status'] = 'CONFLICTING_FINAL_METADATA'
        return 'CONFLICTING_FINAL_METADATA'
    output.extra_details_data['sglang_spec_tokens_details'] = retained
    output.extra_details_data['spec_capture_status'] = 'RETAINED_UNVALIDATED'
    return 'RETAINED_UNVALIDATED'
