// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace shifter_native::ops {

enum class ProjectionPhase { Decode, Prefill, PrefillA4, Verify, VerifyA4 };

// The phase is scoped to the host dispatching or capturing a forward pass.
class ProjectionPhaseScope {
public:
    explicit ProjectionPhaseScope(ProjectionPhase phase) noexcept;
    ~ProjectionPhaseScope();
    ProjectionPhaseScope(const ProjectionPhaseScope&) = delete;
    ProjectionPhaseScope& operator=(const ProjectionPhaseScope&) = delete;

    [[nodiscard]] static ProjectionPhase current() noexcept;

private:
    ProjectionPhase previous_;
};

} // namespace shifter_native::ops
