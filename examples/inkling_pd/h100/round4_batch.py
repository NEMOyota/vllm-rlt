"""Admission ordering for the disposable one-token matched-prefill control."""

import re

from audit import AuditScheduler


class MatchedPrefillScheduler(AuditScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._matched_wave = {}
        self._matched_label = None

    def add_request(self, request):
        tag = re.search(r"round4pair-(reference|pd)-qualhist([0-7])end", request.request_id)
        if self.role != "prefill" or tag is None:
            return super().add_request(request)
        row = int(tag[2])
        if (
            self._matched_label not in (None, tag[1])
            or row in self._matched_wave
            or request.sampling_params.max_tokens != 1
        ):
            raise ValueError("invalid request in one-token matched-prefill wave")
        self._matched_label = tag[1]
        self._matched_wave[row] = request
        if len(self._matched_wave) == 8:
            wave, self._matched_wave = self._matched_wave, {}
            self._matched_label = None
            for i in range(8):
                super().add_request(wave[i])
