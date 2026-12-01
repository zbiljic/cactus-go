package cactus

import (
	"fmt"
	"strings"
)

// ValidateResponse rejects a response whose engine validation reports
// negation or ungrounded field paths, accepting absent metadata. Unflagged
// output still needs application validation.
func ValidateResponse(response Response) error {
	if response.Validation == nil {
		return nil
	}
	if response.Validation.Negation {
		return fmt.Errorf("%w: negation detected", ErrValidation)
	}
	if ungrounded := response.Validation.Ungrounded; len(ungrounded) > 0 {
		return fmt.Errorf("%w: ungrounded fields: %s", ErrValidation, strings.Join(ungrounded, ", "))
	}
	return nil
}
