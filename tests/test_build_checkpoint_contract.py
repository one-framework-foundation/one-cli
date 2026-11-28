from onecli import loopguard


def test_final_checkpoint_preserves_build_and_information_contracts():
    prompt = loopguard.FINAL_CHECKPOINT.format(reason='Action window exhausted', rounds=3)
    assert 'the plan, or' not in prompt
    assert 'information question' in prompt
    assert 'concrete blocker' in prompt
    assert 'unverified' in prompt


def test_shared_answer_policy_requires_plain_language_review():
    from onecli import progress_policy
    assert 'plain adult language' in progress_policy.PROMPT
    assert 'unrequested jargon' in progress_policy.PROMPT
    assert 'Before sending' in progress_policy.PROMPT
    assert 'errors, uncertainty, evidence and open points' in progress_policy.PROMPT
    assert 'explicit requests for detail' in progress_policy.PROMPT


def test_shared_policy_resolves_requirement_conflicts():
    from onecli import progress_policy
    assert 'trace conflicting requirements to the human request' in progress_policy.PROMPT
    assert 'Do not declare a failing test obsolete' in progress_policy.PROMPT


def test_shared_policy_reuses_verified_source_bound_findings():
    from onecli import progress_policy
    assert 'Reuse verified findings with their source references' in progress_policy.PROMPT
    assert 'changed or was not verified' in progress_policy.PROMPT


def test_shared_policy_recovers_failed_writes_without_claiming_success():
    from onecli import progress_policy
    assert "A failed write is not a completed change" in progress_policy.PROMPT
    assert "read back the affected file" in progress_policy.PROMPT


def test_shared_policy_requires_verified_build_progress():
    from onecli import progress_policy
    assert "first verified change" in progress_policy.PROMPT
    assert "successful user acceptance check" in progress_policy.PROMPT
    assert "Reading, announcements and failed writes" in progress_policy.PROMPT
    assert "time limit is a visible stop" in progress_policy.PROMPT


def test_shared_policy_prevents_large_write_cutoffs():
    from onecli import progress_policy
    assert "Before generating a large write" in progress_policy.PROMPT
    assert "small, independently verifiable patches" in progress_policy.PROMPT
    assert "do not replay completed writes" in progress_policy.PROMPT
