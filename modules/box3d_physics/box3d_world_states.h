/**************************************************************************/
/*  box3d_world_states.h                                                  */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include <box3d/box3d.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Box3DWorldStates Box3DWorldStates;

// Copies of a world between steps, down to the impulses its contacts start the next step from, to take it back to.
Box3DWorldStates *box3d_create_world_states(b3WorldId p_world);
void box3d_destroy_world_states(Box3DWorldStates *p_states);

void box3d_save_world_state(Box3DWorldStates *p_states, int p_slot);
// False, with the world untouched, if bodies, shapes or joints were created or destroyed since. Afterwards it hands over the
// user data of the bodies that may have changed: all but static ones and those that slept through it.
bool box3d_restore_world_state(Box3DWorldStates *p_states, int p_slot, void (*p_body_changed)(void *p_user_data, void *p_context), void *p_context);
// Whether the two are the same to the last bit.
bool box3d_do_world_states_match(const Box3DWorldStates *p_states, int p_slot_a, int p_slot_b);

#ifdef __cplusplus
}
#endif
