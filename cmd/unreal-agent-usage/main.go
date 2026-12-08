// Command unreal-agent-usage summarizes token usage, estimated cost, compaction,
// and dropped reasoning (prefix_mismatch) from runner JSONL or session logs.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/unreallabsai/unreal-agent/cmd/internal/usagereport"
)

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "unreal-agent-usage:", err)
		os.Exit(1)
	}
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	flags := flag.NewFlagSet("unreal-agent-usage", flag.ContinueOnError)
	flags.SetOutput(stderr)
	presets := slices.Sorted(func(yield func(string) bool) {
		for name := range usagereport.Presets {
			if !yield(name) {
				return
			}
		}
	})
	preset := flags.String("prices", "", "price preset: "+strings.Join(presets, ", "))
	overrides := []struct {
		name, usage string
		value       *float64
		target      func(*usagereport.Prices) *float64
	}{
		{name: "input-price", usage: "USD per 1M uncached input tokens", target: func(p *usagereport.Prices) *float64 { return &p.Input }},
		{name: "cached-input-price", usage: "USD per 1M cached input tokens", target: func(p *usagereport.Prices) *float64 { return &p.CachedInput }},
		{name: "cache-write-price", usage: "USD per 1M cache-write input tokens", target: func(p *usagereport.Prices) *float64 { return &p.CacheWriteInput }},
		{name: "output-price", usage: "USD per 1M output tokens", target: func(p *usagereport.Prices) *float64 { return &p.Output }},
	}
	for index := range overrides {
		overrides[index].value = flags.Float64(overrides[index].name, -1, overrides[index].usage+"; overrides the preset")
	}
	flags.Usage = func() {
		fmt.Fprintln(stderr, "Usage: unreal-agent-usage [options] [file ...]\n\nReads stdin when no files are given. Files may be runner JSONL or session logs.\n\nOptions:")
		flags.PrintDefaults()
	}
	if err := flags.Parse(args); err != nil {
		return err
	}
	var prices usagereport.Prices
	if *preset != "" {
		var ok bool
		if prices, ok = usagereport.Presets[*preset]; !ok {
			return fmt.Errorf("unknown price preset %q", *preset)
		}
	}
	for _, override := range overrides {
		if *override.value >= 0 {
			*override.target(&prices) = *override.value
		}
	}

	if flags.NArg() == 0 {
		summary, err := usagereport.Read(stdin, prices)
		if err != nil {
			return err
		}
		return usagereport.Write(stdout, "stdin", summary, prices)
	}
	var errs []error
	for _, path := range flags.Args() {
		file, err := os.Open(path)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		summary, err := usagereport.Read(file, prices)
		file.Close()
		if err == nil {
			err = usagereport.Write(stdout, path, summary, prices)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", path, err))
		}
	}
	return errors.Join(errs...)
}
