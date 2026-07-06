<!-- page 0000 -->

signals the slaved devices to begin playing at whatev- er point the sequencer last stopped.

As an example, consider a MIDI system with a master keyboard synthesizer, a sequencer and a drum machine.

■MIDI Out from the keyboard goes to the sequencer in order to record the performance.

■MIDI OUT from the sequencer is connected to MIDI IN of the drum machine and the synthesizer (some sequencers have multiple MIDI Outs, for other ways to do this see Chapter 17).

■Your performance on the synthesizer's keyboard is recorded into the sequencer.

■A drum part you have created for the same song is stored in the drum machine's memory.

■You want to play back the music in the sequencer and have the drum machine play along in sync.

Figure 10-4 illustrates a typical, simple MIDI system setup.

All MIDI sequencers and drum machines have a synchronization option with internal and external sync. Internal sync makes a device a master, with its own timing clock to determine the tempo. In the external sync mode (called MIDI sync on some devices), an instrument uses the Timing Clocks from a master device elsewhere in the system to determine the tempo at which it records and plays. In this example, the sequencer is set to internal sync mode and the drum machine is set to external sync.

When devices that send MIDI Clock aren't play- ing, they continue to send out Timing Clocks. Doing so helps prepare all slave devices to play at the exact tempo, even from the first moment. If Clocks weren't sent out, it would take the slave a few moments to lock up to the master, during which time their play- back could be erratic.

When you press the START button on your sequencer, a MIDI Start byte is sent between two of the Timing Clocks and signals the drum machine to begin at the same time it does. The two machines run in exact synchronization from that moment on. When you press STOP on the sequencer, both units will cease playing. Pressing CONTINUE on the sequencer will make both units start from the point at which they were stopped. Pressing START will start both machines from the first measure of the song again.

If this example of using MIDI Real Time with a sequencer and drum machine seems rather simple, that's because it is. The basic idea to remember in any MIDI system is that one clock-based device acts as the master, while all the rest are slaves. Real Time mes- sages are sent along with all other MIDI Channel and Controller messages. A separate cable is not needed for Real Time information. It is possible to use the MIDI THRU of a synthesizer to connect a drum machine, if your sequencer has only one MIDI OUT.

[IMAGE]

[CAPTION]

<!-- page 0001 -->

[CAPTION]

[IMAGE]

In addition to sequencers and drum machines, there are also some MIDI-controlled digital effects processors that can recognize Timing Clock. For example, many such processors can lock a Digital Delay to MIDI Clock. This provides echoes that stay in time to the music. There are also MIDI-compati- ble metronomes to provide clicks to musicians who rely on MIDI Real Time messages to function.

The popularity of keyboard workstations has grown enormously as the quality of these combina- tion keyboard controller, synthesizer, sequencer, drum machine and effects processors has improved. With everything under one roof, there is no need to think about synchronization of separate machines, it all happens in one place. The same is true of musi- cians using samplers and drum sound modules along with their standard sequencer instead of using a drum machine; the need to use MIDI Real Time diminishes.

There is more to synchronization than just Timing Clocks, Start, Stop and Continue. Later you'll see ways to synchronize sequencers with audio and video tape recorders.

## ACTIVE SENSING

What would happen if one of the MIDI cables in your system was accidentally unplugged while you were performing or playing a sequence? While there is no harm to instruments by plugging and unplugging MIDI cables with the power on, there would be a rather disastrous effect on your music. Any notes that are pressed down when that cable is pulled would simply sustain forever on all the receiving instruments. Any drum machines synchronized to the sequencer would grind to a halt. Not a good thing if your hoping to do an encore.

Because MIDI only travels in one direction in a MIDI cable, a transmitting controller is never aware of whether its signal is being received or not by other instruments. A function in MIDI called Active Sensing is implemented on many instruments to ensure that there will be no "hanging" notes or other problems in the event of a lost connection. The Active Sensing message is a single byte sent about three times every second (every 300 milliseconds to be exact) when no other MIDI data is being sent. Once an instrument begins to receive the Active Sensing message, it will expect to continue receiving data at least 3 times a second. If no MIDI messages of any kind are received after a period of time, the instrument will assume that there is a problem (someone tripped over a cable, or a jealous member of another band pulled it out), and will simply shut down, turning off all notes play- ing at the time. This is most useful for on-stage per- forming, where accidents can and do happen at the worst, most embarrassing times (such as when people are in the audience).

## SYSTEM RESET

In the manual of practically every MIDI instrument, you can find a description of how that instrument behaves when it is first turned on. Some instruments will be in Omni On/Poly while others will be Omni Off/Poly. Some instruments can be set to ignore or recognize Aftertouch, Volume or other MIDI con <!-- page 0002 -->

trollers. Many of these parameters can be changed through MIDI or from the front panel so the instru- ment functions quite differently. The System Reset message commands a receiving instrument to go back to the state it was in when first turned on. This message has no MIDI channel, so it will affect all the instruments connected to the sender. It is included as a Real Time message because it is usually sent only by sequencers, not synthesizers.

## MIDI TIME CODE (MTC)

Synthesizers and sequencers are vital tools in film and video scoring and production as both musical instruments and sound-effects generators. MIDI samplers give movie sound effects designers new palettes of interesting, unique and bizarre sounds. The extensive use of sequencers by composers in film and video scoring has created a new set of needs for synchronization. In the case of sound effects, a sound like a gunshot or door slam must be triggered at just the right moment to match the picture. Writing film music has very special requirements. A section of music-called a cue-must begin and end at very precise moments in the picture. The process of scoring to picture involves synchronizing a sequencer and a video tape machine (VCR).

MIDI Real Time messages coordinate the playback of multiple MIDI devices, ensuring that they run at the same tempo and are synchronized. However, the standard Real Time messages are not enough to han- dle the special needs of film and video work. While Real Time messages are tempo-oriented, film and video are event-oriented.

MIDI Time Code, or MTC, is a MIDI function that links MIDI-the standard of the music world-to SMPTE Time Code, the standard for synchronization in the film and video world. SMPTE stands for Society of Motion Picture and Television Engineers. It is the technical standards organization that devel- oped the techniques used for film and video synchro- nization. They developed a technology called SMPTE time code, which is a sophisticated system used throughout the world for synchronizing video and audio equipment.

Time code is a special audio signal put onto both. audio and video tapes. Contained in the audio signal is a digital code with numbers that can be read and recognized by special synchro- nization equipment connected to the audio output of those machines. When a tape con- taining SMPTE time code is played, the code goes out to the synchronizers, which read the numbers and use them to coordinate other equipment. SMPTE time code is used for locking an audio tape machine to a video tape machine, and MIDI sequencers as well.

The numbers encoded in SMPTE time code do not have a tempo value, like MIDI Real Time Clock mes- sages. Instead they refer to specific points in real time. Real time is just like the clock on the wall, cali- brated in hours, minutes and seconds. SMPTE time code is the same: it stamps a unique number on every moment of a tape with an hour, minute, second and frame. When the code on a tape is played, any other device in the system can know the exact position of the tape currently playing and, with the proper syn- chronization equipment, adjust its own speed to match it. Because of its use in video production, SMPTE time code is accurate down to the frame.

Video tape in the U.S. and many other countries around the world run at a speed of thirty frames per second. Thus time code is accurate to 1/30th of a second. In Europe, video runs at 25 frames per sec- ond, and the time code used there (called EBU code) matches that. Though SMPTE time code was designed initially for video machine synchroniza- tion, it is used routinely for audio recording studio applications.

MTC works by reading time code from an audio or video tape, through a SMPTE to MTC converter. These converters can either be a stand-alone box, or built into a sequencer or computer MIDI interface. As time code is read from a tape, the converter sends the current hour, minute, second, and frame number in MIDI format to a MIDI sequencer or computer program designed to read the MTC mes- sages. The sequencer is given a specific time code number to begin playback, and holds the music's tempo or tempos.

The basic MTC message indicates the current position of the audio or video tape, and is sent four times every frame (120 times per second) in the fol- lowing format:

[IMAGE]

[CAPTION]

<!-- page 0003 -->

Most musicians will use SMPTE time code and MTC to lock a sequencer to audio or video tape. But MTC has another function for those people in film sound effects, live theater production and some other special applications. Events such as triggering a sound effect with a sampler, starting or stopping a sequencer or drum machine remotely, or even adjusting stage lights or video cameras can be auto- matically activated using a special MIDI System Exclusive code designed for use with MTC.

An MTC Event List is a numbered list of events and the SMPTE time that each should occur. The list can be generated by a specialized MTC computer program and sent to MTC devices and other MIDI instruments, indicating when events should be trig- gered and the nature of the events (play a note, record on a track of tape, etc.). The Event List is sent out ahead of time in order to program compatible synchronizers, tape machines, lighting consoles or other special devices with the events and their times. The specialized MTC sequencer receives SMPTE time code from some source, such as a video tape. Whenever an event is just about to happen, another System Exclusive message is sent out to all the devices in the system signaling that it is time to trig- ger the next event in the list. The basic MTC position message is sent in between events to keep all the MTC devices synchronized and ready.

While special MTC compatible machines exist, computers with MIDI interfaces are the primary tools for use with MTC. MTC is usually not transmit- ted over the same cable of a MIDI system as Channel Voice Messages. This helps prevent a MIDI "logjam" from occurring, since the MTC message is sent so often. Figure 10-7 illustrates an example of a basic MTC music sequencing setup for scoring to picture.

## SUMMARY

MIDI Time Code and the other System Real Time commands bring the world of MIDI sequencers and drum machines into the world of multitrack tape recorders and video tape, and ensure perfect syn- chronization. Much of MIDI is geared toward allow- ing a single master instrument or device to have complete control over an entire MIDI system. The Real Time commands maintain that idea for the more complex needs of the recording musician.

[IMAGE]

[CAPTION]

<!-- page 0004 -->

# System Common Messages

☐ here are a small number of MIDI messages that are used to support other MIDI functions and make no sound on their own. They are called System Common Messages. These messages help increase the power and usefulness of MIDI music systems that include sequencers, drum machines, computers and older synthesizers.

## SONG POSITION POINTER

When a Start command is sent through MIDI, all clock-based instruments start playing from the beginning of the song programmed in their memory. If they are sent a Stop while playing, they will cease playing, hold their place in the music, and will play from that point if sent the Continue command.

Professional multitrack tape recorders have the ability to find specific points on a tape and play them. This function-autolocating_makes it much easier to fix or add something to the middle of a recording. You certainly wouldn't want to start at the beginning of a long song each time you wanted to hear the ending. MIDI sequencers and drum machines all have the ability to autolocate by start- ing from a point other than the beginning of a song. It adds ease and power to a MIDI recording system, and saves a lot of time.

However, if you have a drum machine connected to your sequencer and you wish to record a part from bar 32, you would need to set the bar number on the sequencer, set the bar number on the drum machine, put the drum machine into MIDI sync mode, and then press Start on the sequencer. It would be necessary to do this every time you wanted to record or listen to that section of the music.

Fortunately, MIDI takes care of this chore for you with its Song Position Pointer command. Song Position Pointer is used in conjunction with System Real Time messages, the ones that link and synchro- nize the clocks in drum machines and sequencers linked in a system. It works like a MIDI autolocator. When a sequencer or drum machine is set to play from a certain measure, it will send this information out so that other clocked devices can also move to that same measure. When the machines are started by pressing Start on the master, a MIDI Continue message is sent and everything will begin from that exact point. Song Position Pointer could be com- pared to the conductor of an orchestra calling out a bar number for all the musicians to begin playing from, raising the baton, and then starting the music.

When set a playback location other than measure 1 on a sequencer or drum machine, the Song Position Pointer message is sent out. The value that is sent is the number of sixteenth notes from the start of the piece to the desired loca- tion. Any other sequencer or drum machine that is connected to the master, and is set to MIDI Sync mode, will respond by moving up in its own memory to the same location. When Start is pressed on the master, the System Real Time Continue message is sent out and every machine will start from the same location.

[IMAGE]

[CAPTION]

<!-- page 0005 -->

## SONG SELECT

In a situation where you have several pieces of music stored into both a separate sequencer and drum machine, it is handy to be able to choose a song on one machine and have the other machine in the sys- tem play that same choice. In fact, sequencers and drum machines that are able to store many pieces of music can do just that with the MIDI Song Select message.

[CAPTION]

[IMAGE]

You can recall any song in a sequencer by a few button presses on the machine's front panel. As you do so, the sequencer will send out the Song Select message that commands all other machines to call up the same piece. However, just like Program Changes, you must be sure that you have placed the same song into each memory of each device: Song 1 must be in memory 1 of each machine, Song 2 must be in memory 2, etc. Song Select only sends the number of a song memory location. Whatever is in that location will play when a Real Time Start mes- sage is sent.

## TUNE REQUEST

A problem with older analog synthesizers, unlike the digital instruments of today, is that they drift slowly out of tune over a period of time. After a while, the instrument needs retuning. The more sophisticated analog synthesizers included a special Tune button on their front panels, which would trigger an elec- tronic "tuner" in the instrument to automatically retune each oscillator (the actual sound-producing hardware) to be in perfect tune with each other. The problem was the need to reach over to the instru- ment to hit the Tune button occasionally in order to stay in tune.

Those great-sounding, older synthesizers can be commanded to retune their oscillators automatically by sending the System Common Tune Request mes- sage. This accomplishes the same task as you push- ing the Tune button on the instrument. For exam- ple, this command is useful if you place a Tune Request into a sequencer track during a moment of rest (tuning can take a few seconds), so an analog synthesizer can retune during that time. By their nature, digital synthesizers do not need, and will not respond to, Tune Request.

[CAPTION]

[IMAGE]

## END OF SYSTEM EXCLUSIVE

The final System Common message is the End of System Exclusive message. This tells all receiving instruments that a System Exclusive message, such as a memory dump from a synthesizer or sampler, is finished. For more details see Chapter 12 on System Exclusive and its use.

[CAPTION]

[IMAGE]

## SUMMARY

There is still room in the MIDI specification for more System Common messages if a new need arises. In general, System Common messages are used to augment the other types of MIDI messages, and are not complete by themselves. They don't make noises.

<!-- page 0006 -->

# The Mysteries of System Exclusive

he MIDI messages you've learned about to this point all communicate information that is common among all electronic musical instruments. Regardless of whether an instrument produces sound by analog, digital, sampling, or a hybrid of technologies, all MIDI instruments are familiar with the notion of playing notes, bending pitch with a wheel, adding expressive modulation, pressing pedals, changing their program, and so forth. All MIDI sequencers and drum machines lock together, match their tempos, and start and stop as one. MIDI is the common language spoken by syn- thesizers of every make, model and price—the tech- nological "melting pot."

System Exclusive messages are different. They are used for exchanging information that is unique to one particular instrument, and for transmitting spe- cial non-music, event-oriented information. There are three types of System Exclusive Messages:

■System Exclusive (with manufacturer ID numbers)

■Universal System Exclusive (Non-Real Time)

■Universal System Exclusive (Real Time)

Manufacturers of MIDI instruments use the first type of System Exclusive (or Sysex for short) mes- sage mainly to provide access to the contents of an instrument's memory. This is in contrast to what happens when pressing a program or patch button on a synthesizer to recall a patch. MIDI Program Change messages send only the number of the mem- ory location, not the data of the patch itself.

System Exclusive encapsulates the actual parame- ter data of a single patch or the entire memory of an instrument and sends it via the MIDI OUT port. When another instrument of the same make and model receives the data, it is recognized as being the same type of data it uses, and stores it in its own memory. The receiving instrument now has the same patch information and will produce the same sounds. Sysex data can be transmitted between two of the same type of instrument, or, more important- ly, between an instrument and a computer.

[IMAGE]

[CAPTION]

<!-- page 0007 -->

System Exclusive messages are used in a number of ways:

■Sending patch parameter information from a MIDI instrument to a computer for storage or editing.

■Transmitting the patterns from one drum machine to another, or to a computer.

■Transmitting the memory of a digital sampler to a computer for editing or to another sampler.

■Sending song data from a stand-alone sequencer to another sequencer or a computer for storage.

■Manipulating individual parameters from the front panel of an instrument for use as a remote control by another of the same instrument.

Figure 12-1 shows the format of a System Exclusive message. The first byte is the Status mes- sage for System Exclusive. The second byte is the Manufacturer's Identification number. Every manu- facturer of MIDI instruments is given a unique ID number for all of their products by one of two offi- cial MIDI standards organizations. For all Japanese manufacturers the organization is the Japanese MIDI Standards Committee (JMSC). The rest of the world is governed by the MIDI Manufacturers Association (MMA). A manufacturer uses the same ID number for all their products that need System Exclusive. Each company has complete control over the format and content of any System Exclusive messages using their ID number. These formats are not secrets, and can usually be found in the back of most instrument's manual. Other companies can make products compatible with those Sysex codes, if they wish, but they may not change anything about it. For example, there are MIDI data storage devices that use manufacturers' Sysex codes to command an instrument to transmit its entire memory via Sysex and store it on a floppy disk for later recall.

System Exclusive messages don't have a normal MIDI Channel number. When an instrument receives a "Start of Exclusive" byte, it first checks the following Manufacturer ID number to see if it matches its own brand or not. If the ID number is from a different company, the receiver ignores the rest of the data until the "End Of Exclusive" byte is received to indicate the packet is finished.

The code immediately after the manufacturer ID is the instrument's model number. Once again, the receiver determines if the message is specifically for it, or possibly for another type of instrument made by the same company. If the model identification is different, it will ignore the rest of the message.

Usually, there is information immediately follow- ing the ID number to indicate the type of instru- ment and the MIDI channel of the sender. After that, the actual data is sent. A System Exclusive message always concludes with the "End Of Exclusive" message.

There is no predetermined number of data bytes within a System Exclusive message. There will be as many bytes as are needed to send the information along. A typical single patch may be anywhere from a few dozen to several hundred bytes of data. MIDI instruments have a bulk dump function that will send the entire contents of their memories. A bulk dump can be thousands of bytes long.

Programmable synthesizers all use memory cards for storing banks of patches. Those cards can be used to move a bank of patches from one to another of the same instrument. So why the need for Sysex? One of the most functional uses is for the transfer of the memory contents of instruments to a computer for storage, organization, and later retrieval. Using your computer and an editor/librarian software program to keep track of large volumes of patches makes it possible to find any "needle in the haystack" patch quickly. (See more on these software programs in Chapter 13.)

[IMAGE]

[CAPTION]