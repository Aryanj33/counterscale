import React from "react";
import { Card } from "~/components/ui/card";
import { Button } from "~/components/ui/button";

export default function NotFound() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-8">
      <img
        src="/counterscale-logo.webp"
        alt="CounterScale Logo"
        className="w-32 mb-4"
      />
      <Card className="w-full max-w-md p-8 text-center">
        <div className="mb-6">
          <h1 className="text-2xl font-bold text-destructive mb-2">404 - Page Not Found</h1>
          <p className="text-muted-foreground mb-4">
            Sorry, we couldn't find what you were looking for.
          </p>
        </div>
        <Button asChild className="w-full">
          <a href="/">← Go Back Home</a>
        </Button>
      </Card>
    </div>
  );
} 